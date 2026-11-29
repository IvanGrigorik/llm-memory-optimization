
// W4A16 GEMM specialised for m=64, k=4096 (group 128), arbitrary n.
// 80-column block tile: n=11008 gives exactly 138 blocks, i.e. one block per SM
// on the 142-SM part (the 32-column/344-block version needed ceil(344/142)=3
// blocks on some SMs and 2 on others, so 19% of the machine's work was
// unbalanced; 138 blocks also cut the L2 re-reads of the x tile by 2.5x).
//
// 640 threads = 20 warps: 4 row bands x 5 column bands, one 16x16 accumulator
// fragment per warp.  k tile = a whole 128-k group.
//
// Exact with one mma per k16: the weights are staged as the exact integers
// (q-8) and a group accumulator is folded into the total every 128 k with the
// exact FP16->FP32 group scale:
//     y[r][c] = sum_g s[c][g] * sum_{k in g} x[r][k]*(q[c][k]-8)
// so products are exact in FP32 and there is a single rounding per fold.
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

#define CBLK 80
#define KT   128
#define LDX  136
#define NTHR 640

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

// bit-cast of a 32-bit value that already holds two halves (no instructions)
__device__ __forceinline__ __half2 u32_as_h2(unsigned int u) {
    return *reinterpret_cast<const __half2*>(&u);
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
    out[0] = __hsub2(u32_as_h2(__byte_perm(P, Q, 0x5410)), M);   // a0 a1
    out[1] = __hsub2(u32_as_h2(__byte_perm(R, S, 0x5410)), M);   // a2 a3
    out[2] = __hsub2(u32_as_h2(__byte_perm(P, Q, 0x7632)), M);   // a4 a5
    out[3] = __hsub2(u32_as_h2(__byte_perm(R, S, 0x7632)), M);   // a6 a7
}

using namespace nvcuda;

__global__ __launch_bounds__(NTHR, 1) void w4a16_gemm_kernel(const __half* __restrict__ x,
                                                             const unsigned int* __restrict__ pw,
                                                             const __half* __restrict__ ps,
                                                             __half* __restrict__ y, int m, int n, int k) {
    __shared__ __align__(16) __half sx[64][LDX];    // x tile      [row][kk]
    __shared__ __align__(16) __half sw[CBLK][LDX];  // weights     [col][kk] = (q-8)

    const int c0   = blockIdx.x * CBLK;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (warp & 3) * 16;               // 4 row bands
    const int col0 = (warp >> 2) * 16;              // 5 column bands
    const int tl   = lane & 3;                      // accumulator column pair

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc, accg;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
    wmma::fill_fragment(acc, 0.0f);
    wmma::fill_fragment(accg, 0.0f);

    // ---- staging roles (clamped, so the loop stays branch free)
    const int dcl  = tid % CBLK;                    // tile-local column
    const int dwr  = tid / CBLK;                    // 0..7 -> word rows 2dwr, 2dwr+1
    const int xr   = tid >> 3;                      // x row 0..63 (threads 0..511)
    const int xj   = (tid & 7) * 8;                 // 0/8/.../56 halves (and +64)
    const int dcol = (c0 + dcl < n) ? (c0 + dcl) : (n - 1);
    const int xrc  = (xr < m) ? xr : (m - 1);

    float4* const dx0 = (float4*)&sx[xr][xj];
    float4* const dx1 = (float4*)&sx[xr][64 + xj];
    float4* const dw0 = (float4*)&sw[dcl][dwr * 16];
    float4* const dw1 = (float4*)&sw[dcl][dwr * 16 + 8];
    const __half* xp = x + (size_t)xrc * k + xj;
    const unsigned int* wp0 = pw + (size_t)(2 * dwr) * n + dcol;      // word row 2dwr
    const unsigned int* wp1 = pw + (size_t)(2 * dwr + 1) * n + dcol;  // word row 2dwr+1
    const long wstep = 16L * n;                                       // 16 words per group
    const int ntile = k / KT;

    unsigned int wpf0 = wp0[0], wpf1 = wp1[0];
    float4 nx0 = *((const float4*)(xp));
    float4 nx1 = *((const float4*)(xp + 64));

    // scale pairs of this lane's four accumulator columns
    const int cA = (c0 + col0 + 2 * tl < n - 1) ? (c0 + col0 + 2 * tl) : (n - 2);
    const int cB = (c0 + col0 + 8 + 2 * tl < n - 1) ? (c0 + col0 + 8 + 2 * tl) : (n - 2);
    const __half* spA = ps + (size_t)cA;
    const __half* spB = ps + (size_t)cB;

#define STAGE_X                                                        \
    if (tid < 512) { *dx0 = nx0; *dx1 = nx1; }
#define STAGE_W(W0, W1)                                                \
    {                                                                  \
        __half2 o0[4], o1[4];                                          \
        dequant_one(W0, o0);                                           \
        dequant_one(W1, o1);                                           \
        *dw0 = *((float4*)o0);                                         \
        *dw1 = *((float4*)o1);                                         \
    }
#define MMA_TILE                                                       \
    _Pragma("unroll")                                                  \
    for (int q = 0; q < KT / 16; ++q) {                                \
        wmma::load_matrix_sync(fa, &sx[row0][q * 16], LDX);            \
        wmma::load_matrix_sync(fb, &sw[col0][q * 16], LDX);            \
        wmma::mma_sync(accg, fa, fb, accg);                            \
    }
#define FOLD(SA, SB)                                                   \
    {                                                                  \
        acc.x[0] += (SA).x * accg.x[0];                                 \
        acc.x[1] += (SA).y * accg.x[1];                                 \
        acc.x[2] += (SA).x * accg.x[2];                                 \
        acc.x[3] += (SA).y * accg.x[3];                                 \
        acc.x[4] += (SB).x * accg.x[4];                                 \
        acc.x[5] += (SB).y * accg.x[5];                                 \
        acc.x[6] += (SB).x * accg.x[6];                                 \
        acc.x[7] += (SB).y * accg.x[7];                                 \
        accg.x[0] = 0.f; accg.x[1] = 0.f; accg.x[2] = 0.f; accg.x[3] = 0.f; \
        accg.x[4] = 0.f; accg.x[5] = 0.f; accg.x[6] = 0.f; accg.x[7] = 0.f; \
    }

    // The group fold is deferred by one iteration so its 8 dependent FFMAs are
    // issued right after the barrier, overlapping the other warps' tensor phase,
    // and the group scale is prefetched a group ahead (its global load then has
    // a whole staging phase of slack).
    float2 nA = __half22float2(*((const __half2*)(spA)));
    float2 nB = __half22float2(*((const __half2*)(spB)));
    spA += n; spB += n;
    float2 pA = nA, pB = nB;
    for (int t = 0; t + 1 < ntile; ++t) {
        STAGE_X
        if (tid < 512) {
            nx0 = *((const float4*)(xp + KT));
            nx1 = *((const float4*)(xp + KT + 64));
            xp += KT;
        }
        STAGE_W(wpf0, wpf1)
        wpf0 = wp0[wstep];
        wpf1 = wp1[wstep];
        wp0 += wstep;
        wp1 += wstep;
        __syncthreads();
        if (t) FOLD(pA, pB)                    // fold group t-1 with its scale
        MMA_TILE
        __syncthreads();
        pA = nA; pB = nB;                      // scale of group t
        nA = __half22float2(*((const __half2*)(spA)));   // scale of group t+1
        nB = __half22float2(*((const __half2*)(spB)));
        spA += n; spB += n;
    }
    // ---- last tile: everything is already in registers
    STAGE_X
    STAGE_W(wpf0, wpf1)
    __syncthreads();
    FOLD(pA, pB)                               // fold group ntile-2
    MMA_TILE
    __syncthreads();
    FOLD(nA, nB)                               // fold group ntile-1
    __syncthreads();     // the staging buffers are reused by the epilogue
#undef STAGE_X
#undef STAGE_W
#undef MMA_TILE
#undef FOLD

    // ---- epilogue: reuse the staging as float scratch (20 warps x 256 floats)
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
