
// W4A16 GEMM specialised for m=64, k=4096 (group 128), arbitrary n.
// 80-column block tile: n=11008 gives exactly 138 blocks, one per SM.
// 640 threads = 20 warps.  k tile = a whole 128-k group.
//
// Exact with one mma per k16: weights are staged as the exact integers (q-8)
// and a group accumulator is folded into the total every 128 k with the exact
// FP16->FP32 group scale:
//     y[r][c] = sum_g s[c][g] * sum_{k in g} x[r][k]*(q[c][k]-8)
//
// The shared-memory pipe (ldmatrix) is the limit; its cost is
// 256/cols + 256/rows bytes per output of a warp's tile.  Each warp therefore
// owns 32 rows x 16 columns (two 16x16 accumulators sharing one B fragment):
// 24 B/output instead of 32 (-25% shared traffic), while the block still runs
// 20 warps because each group's k range is split two ways (warps 0-9 take k16
// steps 0-3, warps 10-19 steps 4-7).  The two halves are summed once in the
// epilogue through the free weight staging buffer.
//
// Staging is arranged so that 16 consecutive lanes write one 128-halves row of
// the weight tile contiguously (16 B each, 256 B per half-warp) instead of the
// previous one-word-per-thread pattern that touched 32 different 272 B rows.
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
    const int split = warp / 10;                    // which half of the group's k16 steps
    const int tile  = warp - split * 10;            // 2 row bands x 5 column bands
    const int row0  = (tile & 1) * 32;
    const int col0  = (tile >> 1) * 16;
    const int tl    = lane & 3;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1, accg0, accg1;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);
    wmma::fill_fragment(accg0, 0.0f);
    wmma::fill_fragment(accg1, 0.0f);

    // ---- staging roles
    // weights: half-warp per column, each lane one packed word of the group
    const int wcol = tid >> 4;                      // 0..39, second pass +40
    const int wj   = tid & 15;                      // word row 0..15 of the group
    // x: 8 lanes per row (16 B each), 2 passes over the 64 rows
    const int xr0  = tid >> 3;                      // 0..79 (clamped)
    const int xj   = (tid & 7) * 8;

    const int dcolA = (c0 + wcol < n) ? (c0 + wcol) : (n - 1);
    const int dcolB = (c0 + wcol + 40 < n) ? (c0 + wcol + 40) : (n - 1);
    const int xrc   = (xr0 < m) ? xr0 : (m - 1);

    float4* const dwA = (float4*)&sw[wcol][wj * 8];
    float4* const dwB = (float4*)&sw[wcol + 40][wj * 8];
    const unsigned int* wpA = pw + (size_t)wj * n + dcolA;
    const unsigned int* wpB = pw + (size_t)wj * n + dcolB;
    const long wstep = 16L * n;

    float4* const dx0 = (float4*)&sx[xr0][xj];
    float4* const dx1 = (float4*)&sx[xr0][64 + xj];
    const __half* xp = x + (size_t)xrc * k + xj;
    const int ntile = k / KT;

    // ldmatrix bases for this warp's half of the group
    const __half* const pa0 = &sx[row0][split * 64];
    const __half* const pa1 = &sx[row0 + 16][split * 64];
    const __half* const pb  = &sw[col0][split * 64];

    // scale pairs of this lane's four accumulator columns
    const int cA = (c0 + col0 + 2 * tl < n - 1) ? (c0 + col0 + 2 * tl) : (n - 2);
    const int cB = (c0 + col0 + 8 + 2 * tl < n - 1) ? (c0 + col0 + 8 + 2 * tl) : (n - 2);
    const __half* spA = ps + (size_t)cA;
    const __half* spB = ps + (size_t)cB;

    unsigned int wcA = wpA[0], wcB = wpB[0];
    float4 nx0 = *((const float4*)(xp));
    float4 nx1 = *((const float4*)(xp + 64));

#define STAGE_X                                                        \
    if (xr0 < 64) {                                                    \
        *dx0 = nx0;                                                    \
        *dx1 = nx1;                                                    \
    }
#define LOAD_X(OFF)                                                    \
    nx0 = *((const float4*)(xp + (OFF)));                              \
    nx1 = *((const float4*)(xp + (OFF) + 64));                         \
    xp += (OFF);
#define STAGE_W                                                       \
    {                                                                  \
        __half2 o0[4], o1[4];                                          \
        dequant_one(wcA, o0);                                          \
        dequant_one(wcB, o1);                                          \
        *dwA = *((float4*)o0);                                         \
        *dwB = *((float4*)o1);                                         \
    }
#define FOLD                                                           \
    {                                                                  \
        const float2 sA = __half22float2(*((const __half2*)(spA)));     \
        const float2 sB = __half22float2(*((const __half2*)(spB)));     \
        acc0.x[0] += sA.x * accg0.x[0];                                 \
        acc0.x[1] += sA.y * accg0.x[1];                                 \
        acc0.x[2] += sA.x * accg0.x[2];                                 \
        acc0.x[3] += sA.y * accg0.x[3];                                 \
        acc0.x[4] += sB.x * accg0.x[4];                                 \
        acc0.x[5] += sB.y * accg0.x[5];                                 \
        acc0.x[6] += sB.x * accg0.x[6];                                 \
        acc0.x[7] += sB.y * accg0.x[7];                                 \
        acc1.x[0] += sA.x * accg1.x[0];                                 \
        acc1.x[1] += sA.y * accg1.x[1];                                 \
        acc1.x[2] += sA.x * accg1.x[2];                                 \
        acc1.x[3] += sA.y * accg1.x[3];                                 \
        acc1.x[4] += sB.x * accg1.x[4];                                 \
        acc1.x[5] += sB.y * accg1.x[5];                                 \
        acc1.x[6] += sB.x * accg1.x[6];                                 \
        acc1.x[7] += sB.y * accg1.x[7];                                 \
        wmma::fill_fragment(accg0, 0.0f);                               \
        wmma::fill_fragment(accg1, 0.0f);                               \
        spA += n; spB += n;                                             \
    }
#define MMA_TILE                                                       \
    _Pragma("unroll")                                                  \
    for (int q = 0; q < 4; ++q) {                                      \
        wmma::load_matrix_sync(fa0, pa0 + q * 16, LDX);                \
        wmma::load_matrix_sync(fa1, pa1 + q * 16, LDX);                \
        wmma::load_matrix_sync(fb, pb + q * 16, LDX);                  \
        wmma::mma_sync(accg0, fa0, fb, accg0);                         \
        wmma::mma_sync(accg1, fa1, fb, accg1);                         \
    }

    for (int t = 0; t + 1 < ntile; ++t) {
        STAGE_X
        LOAD_X(KT)
        STAGE_W
        wcA = wpA[wstep];
        wcB = wpB[wstep];
        wpA += wstep;
        wpB += wstep;
        __syncthreads();
        MMA_TILE
        __syncthreads();
        FOLD
    }
    // ---- last tile: everything is already in registers
    STAGE_X
    STAGE_W
    __syncthreads();
    MMA_TILE
    __syncthreads();
    FOLD
    __syncthreads();     // the staging buffers are reused by the epilogue
#undef STAGE_X
#undef LOAD_X
#undef STAGE_W
#undef MMA_TILE
#undef FOLD

    // ---- epilogue: warps 0-9 publish their partial, warps 10-19 add and store
    float* buf = reinterpret_cast<float*>(&sw[0][0]);
    if (split == 0) {
        float* b = buf + tile * 512;
        wmma::store_matrix_sync(b, acc0, 16, wmma::mem_row_major);
        wmma::store_matrix_sync(b + 256, acc1, 16, wmma::mem_row_major);
    }
    __syncthreads();
    if (split == 1) {
        const float* b = buf + tile * 512;
        const int r  = lane >> 2;
        const int cc = (lane & 3) * 2;
        const int colb = c0 + col0 + cc;
#define EMIT(AV, BB, ROWB)                                             \
        _Pragma("unroll")                                              \
        for (int ro = 0; ro < 2; ++ro) {                               \
            const int rw = (ROWB) + r + ro * 8;                        \
            if (rw < m) {                                              \
                __half* dst = y + (size_t)rw * n;                      \
                _Pragma("unroll")                                      \
                for (int g2 = 0; g2 < 2; ++g2) {                       \
                    const int idx = 4 * g2 + 2 * ro;                   \
                    const int e = (r + ro * 8) * 16 + cc + 8 * g2;     \
                    const __half2 o = __floats2half2_rn((AV)[idx] + (BB)[e], \
                                                        (AV)[idx + 1] + (BB)[e + 1]); \
                    const int cl = colb + 8 * g2;                      \
                    if (cl + 2 <= n) *((__half2*)(dst + cl)) = o;      \
                    else if (cl < n) dst[cl] = __low2half(o);          \
                }                                                      \
            }                                                          \
        }
        EMIT(acc0.x, b, row0)
        EMIT(acc1.x, (b + 256), (row0 + 16))
#undef EMIT
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + CBLK - 1) / CBLK);
    w4a16_gemm_kernel<<<grid, NTHR, 0, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
