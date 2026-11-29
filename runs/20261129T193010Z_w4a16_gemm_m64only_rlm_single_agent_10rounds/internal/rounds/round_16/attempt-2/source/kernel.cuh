
// W4A16 GEMM specialised for m=64, k=4096 (group 128), arbitrary n.
// 64x32 block tile (344 blocks over 142 SMs), 256 threads = 8 warps, one 16x16
// accumulator fragment per warp (4 row bands x 2 column bands).
//
// Exact with half the tensor work: weights are staged as the exact integers
// (q-8) so one mma per k16 step suffices, and a group accumulator is folded
// into the total with the exact FP16->FP32 group scale:
//     y[r][c] = sum_g s[c][g] * sum_{k in g} x[r][k]*(q[c][k]-8)
//
// This round, all the remaining latency is taken off the critical path:
//  * the k tile is a whole 128-k group, and the packed words for group g+1 are
//    prefetched while group g is staged (the word load was the top stall);
//  * the group's two scale pairs are loaded at the top of the group, so their
//    latency is covered by the tile itself;
//  * the group accumulator is folded every 64 k (two 4-deep mma chains instead
//    of one 8-deep chain) and reset immediately, shortening its live range;
//  * the last tile is peeled, so the loop body has no bounds select or branch.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

constexpr int W4_GROUP = 128;

__global__ void w4a16_repack_kernel(const unsigned int* __restrict__ qweight,
                                    const __half* __restrict__ scales,
                                    unsigned int* __restrict__ packed_w,
                                    __half* __restrict__ packed_s,
                                    int n, int nw, int ng) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nw * n; i += stride) {
        const int word = i / n;
        const int col = i - word * n;
        packed_w[i] = qweight[(size_t)col * nw + word];
    }
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < ng * n; i += stride) {
        const int g = i / n;
        const int col = i - g * n;
        packed_s[i] = scales[(size_t)col * ng + g];
    }
}

#define CBLK 32
#define KT   128
#define LDX  136
#define NTHR 256

__global__ void w4a16_gemm_kernel(const __half*, const unsigned int*, const __half*, __half*, int, int, int);

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int nw = k / 8, ng = k / W4_GROUP;
    const long long tot = (long long)nw * n;
    const int threads = 256;
    int blocks = (int)((tot + threads - 1) / threads);
    if (blocks > 4096) blocks = 4096;
    if (blocks < 1) blocks = 1;
    w4a16_repack_kernel<<<blocks, threads, 0, stream>>>(qweight, scales, packed_w, packed_s, n, nw, ng);
    cudaFuncSetAttribute((const void*)w4a16_gemm_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
}

__device__ __forceinline__ __half2 h2_from_u32(unsigned int u) {
    return __halves2half2(__ushort_as_half((unsigned short)(u & 0xFFFFu)),
                          __ushort_as_half((unsigned short)(u >> 16)));
}

// One packed word -> 8 halves equal to (nibble - 8), exact.
__device__ __forceinline__ void dequant_one(unsigned int A, __half2* out) {
    const unsigned int C64 = 0x64646464u;
    const unsigned int Xa = A & 0x0F0F0F0Fu;         // a0 a2 a4 a6
    const unsigned int Xb = (A >> 4) & 0x0F0F0F0Fu;  // a1 a3 a5 a7
    const unsigned int P = __byte_perm(Xa, C64, 0x4240);   // 1024+a0 , 1024+a4
    const unsigned int Q = __byte_perm(Xb, C64, 0x4240);   // 1024+a1 , 1024+a5
    const unsigned int R = __byte_perm(Xa, C64, 0x4341);   // 1024+a2 , 1024+a6
    const unsigned int S = __byte_perm(Xb, C64, 0x4341);   // 1024+a3 , 1024+a7
    const __half2 M = __floats2half2_rn(1032.f, 1032.f);
    out[0] = __hsub2(h2_from_u32(__byte_perm(P, Q, 0x5410)), M);   // a0 a1
    out[1] = __hsub2(h2_from_u32(__byte_perm(R, S, 0x5410)), M);   // a2 a3
    out[2] = __hsub2(h2_from_u32(__byte_perm(P, Q, 0x7632)), M);   // a4 a5
    out[3] = __hsub2(h2_from_u32(__byte_perm(R, S, 0x7632)), M);   // a6 a7
}

using namespace nvcuda;

__global__ __launch_bounds__(NTHR, 3) void w4a16_gemm_kernel(const __half* __restrict__ x,
                                                             const unsigned int* __restrict__ pw,
                                                             const __half* __restrict__ ps,
                                                             __half* __restrict__ y, int m, int n, int k) {
    __shared__ __align__(16) __half sx[64][LDX];    // x tile      [row][kk]
    __shared__ __align__(16) __half sw[CBLK][LDX];  // weights     [col][kk] = (q-8)

    const int c0   = blockIdx.x * CBLK;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (warp & 3) * 16;
    const int col0 = (warp >> 2) * 16;
    const int tl   = lane & 3;                      // accumulator column pair

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc, accg;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
    wmma::fill_fragment(acc, 0.0f);
    wmma::fill_fragment(accg, 0.0f);

    // ---- staging roles (clamped, so the loop stays branch free)
    const int sl   = tid & 31;                      // tile-local column
    const int dwr  = tid >> 5;                      // word rows dwr and dwr+8
    const int xr0  = tid >> 3;                      // x row 0..31 (and +32)
    const int xq   = (tid & 7) * 8;                 // 0/8/.../56 halves (and +64)
    const int dcol = (c0 + sl < n) ? (c0 + sl) : (n - 1);
    const int xr0c = (xr0 < m) ? xr0 : (m - 1);
    const int xr1c = (xr0 + 32 < m) ? (xr0 + 32) : (m - 1);

    float4* const dx0 = (float4*)&sx[xr0][xq];
    float4* const dx1 = (float4*)&sx[xr0 + 32][xq];
    float4* const dw0 = (float4*)&sw[sl][dwr * 8];
    float4* const dw1 = (float4*)&sw[sl][(dwr + 8) * 8];
    const __half* xp0 = x + (size_t)xr0c * k + xq;
    const __half* xp1 = x + (size_t)xr1c * k + xq;
    const unsigned int* wp0 = pw + (size_t)dwr * n + dcol;        // word row dwr
    const unsigned int* wp1 = pw + (size_t)(dwr + 8) * n + dcol;  // word row dwr+8
    const long wstep = 16L * n;                                   // 16 words per group
    const int ntile = k / KT;

    unsigned int wpf0 = wp0[0], wpf1 = wp1[0];   // words of group 0
    float4 nx0 = *((const float4*)(xp0));
    float4 nx1 = *((const float4*)(xp1));
    float4 nx2 = *((const float4*)(xp0 + 64));
    float4 nx3 = *((const float4*)(xp1 + 64));

    // scale pairs of this lane's four accumulator columns
    const __half* spA = ps + (size_t)(c0 + col0 + 2 * tl);
    const __half* spB = spA + 8;
    float2 sA = __half22float2(*((const __half2*)(spA)));
    float2 sB = __half22float2(*((const __half2*)(spB)));
    spA += n; spB += n;

#define STAGE_X                                                        \
    *dx0 = nx0;                                                        \
    *(dx0 + 8) = nx2;                                                  \
    *dx1 = nx1;                                                        \
    *(dx1 + 8) = nx3;
#define STAGE_W(W0, W1)                                                \
    {                                                                  \
        __half2 o0[4], o1[4];                                          \
        dequant_one(W0, o0);                                           \
        dequant_one(W1, o1);                                           \
        *dw0 = *((float4*)o0);                                         \
        *dw1 = *((float4*)o1);                                         \
    }
#define FOLD()                                                         \
    {                                                                  \
        acc.x[0] += sA.x * accg.x[0];                                   \
        acc.x[1] += sA.y * accg.x[1];                                   \
        acc.x[2] += sA.x * accg.x[2];                                   \
        acc.x[3] += sA.y * accg.x[3];                                   \
        acc.x[4] += sB.x * accg.x[4];                                   \
        acc.x[5] += sB.y * accg.x[5];                                   \
        acc.x[6] += sB.x * accg.x[6];                                   \
        acc.x[7] += sB.y * accg.x[7];                                   \
        accg.x[0] = 0.f; accg.x[1] = 0.f; accg.x[2] = 0.f; accg.x[3] = 0.f; \
        accg.x[4] = 0.f; accg.x[5] = 0.f; accg.x[6] = 0.f; accg.x[7] = 0.f; \
    }
#define MMA_TILE                                                       \
    _Pragma("unroll")                                                  \
    for (int q = 0; q < KT / 16; ++q) {                                \
        wmma::load_matrix_sync(fa, &sx[row0][q * 16], LDX);            \
        wmma::load_matrix_sync(fb, &sw[col0][q * 16], LDX);            \
        wmma::mma_sync(accg, fa, fb, accg);                            \
        if (q == 3) FOLD()                                             \
    }                                                                  \
    FOLD()

    for (int t = 0; t + 1 < ntile; ++t) {
        STAGE_X
        nx0 = *((const float4*)(xp0 + KT));
        nx1 = *((const float4*)(xp1 + KT));
        nx2 = *((const float4*)(xp0 + KT + 64));
        nx3 = *((const float4*)(xp1 + KT + 64));
        xp0 += KT;
        xp1 += KT;
        STAGE_W(wpf0, wpf1)
        wpf0 = wp0[wstep];
        wpf1 = wp1[wstep];
        wp0 += wstep;
        wp1 += wstep;
        __syncthreads();
        MMA_TILE
        // next group's scale pairs, latency covered by the tile above
        sA = __half22float2(*((const __half2*)(spA)));
        sB = __half22float2(*((const __half2*)(spB)));
        spA += n; spB += n;
        __syncthreads();
    }
    // ---- last tile: everything is already in registers
    STAGE_X
    STAGE_W(wpf0, wpf1)
    __syncthreads();
    MMA_TILE
    __syncthreads();     // sx is reused as the epilogue scratch
#undef STAGE_X
#undef STAGE_W
#undef FOLD
#undef MMA_TILE

    // ---- epilogue: reuse the x staging as float scratch
    float* buf = reinterpret_cast<float*>(&sx[0][0]) + warp * 256;
    wmma::store_matrix_sync(buf, acc, 16, wmma::mem_row_major);
    __syncwarp();
    const int r = lane >> 1;
    const int c = (lane & 1) * 8;
    const int row = row0 + r;
    const int colb = c0 + col0 + c;
    if (row < m) {
        __half2 o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
            o[j] = __floats2half2_rn(buf[r * 16 + c + 2 * j], buf[r * 16 + c + 2 * j + 1]);
        __half* dst = y + (size_t)row * n + colb;
        if (colb + 8 <= n) {
            *((float4*)dst) = *((float4*)o);
        } else {
            const __half* oh = (const __half*)o;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (colb + j < n) dst[j] = oh[j];
        }
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + CBLK - 1) / CBLK);
    w4a16_gemm_kernel<<<grid, NTHR, 0, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
