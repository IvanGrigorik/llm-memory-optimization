
// W4A16 GEMM specialised for m=64, k=4096 (group 128), arbitrary n.
// 80-column block tile: n=11008 gives exactly 138 blocks, one per SM.
// 320 threads = 10 warps arranged as 2 row bands x 5 column bands, so each warp
// owns TWO 16x16 accumulator fragments (rows row0..row0+31 of its column band)
// and reuses one B ldmatrix for two mma steps.  That is the point of this
// round: the kernel is limited by the shared-memory pipe (mio_throttle was the
// top stall, and the ldmatrix stream is ~8x the shared-store stream), so the
// A/B ldmatrix redundancy drops from 20 warps x (1 A + 1 B) per k16 to
// 10 warps x (2 A + 1 B) per k16 = 25% fewer shared wavefronts for the same
// number of mmas.
//
// Exact with one mma per k16: weights are staged as the exact integers (q-8)
// and a group accumulator is folded into the total every 128 k with the exact
// FP16->FP32 group scale:
//     y[r][c] = sum_g s[c][g] * sum_{k in g} x[r][k]*(q[c][k]-8)
// so every product is exact in FP32 and there is one rounding per fold.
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
#define NTHR 320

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
    const int row0 = (warp & 1) * 32;               // 2 row bands of 32 rows
    const int col0 = (warp >> 1) * 16;              // 5 column bands
    const int tl   = lane & 3;                      // accumulator column pair

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1, accg0, accg1;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa0, fa1;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);
    wmma::fill_fragment(accg0, 0.0f);
    wmma::fill_fragment(accg1, 0.0f);

    // ---- staging roles (clamped, so the loop stays branch free)
    const int dcl  = tid % CBLK;                    // tile-local column
    const int dwr  = tid / CBLK;                    // 0..3 -> word rows 4dwr..4dwr+3
    const int xr   = tid >> 2;                      // x row 0..63 (threads 0..255)
    const int xj   = (tid & 3) * 32;                // 0/32/64/96 halves
    const int dcol = (c0 + dcl < n) ? (c0 + dcl) : (n - 1);
    const int xrc  = (xr < m) ? xr : (m - 1);

    float4* const dx0 = (float4*)&sx[xr][xj];
    float4* const dx1 = (float4*)&sx[xr][xj + 8];
    float4* const dx2 = (float4*)&sx[xr][xj + 16];
    float4* const dx3 = (float4*)&sx[xr][xj + 24];
    float4* const dw0 = (float4*)&sw[dcl][dwr * 32];
    float4* const dw1 = (float4*)&sw[dcl][dwr * 32 + 8];
    float4* const dw2 = (float4*)&sw[dcl][dwr * 32 + 16];
    float4* const dw3 = (float4*)&sw[dcl][dwr * 32 + 24];
    const __half* xp = x + (size_t)xrc * k + xj;
    const unsigned int* wp0 = pw + (size_t)(4 * dwr) * n + dcol;
    const unsigned int* wp1 = pw + (size_t)(4 * dwr + 1) * n + dcol;
    const unsigned int* wp2 = pw + (size_t)(4 * dwr + 2) * n + dcol;
    const unsigned int* wp3 = pw + (size_t)(4 * dwr + 3) * n + dcol;
    const long wstep = 16L * n;                     // 16 words per 128-k group
    const int ntile = k / KT;

    unsigned int wc0 = wp0[0], wc1 = wp1[0], wc2 = wp2[0], wc3 = wp3[0];
    float4 nx0, nx1, nx2, nx3;
    if (tid < 256) {
        nx0 = *((const float4*)(xp));
        nx1 = *((const float4*)(xp + 8));
        nx2 = *((const float4*)(xp + 16));
        nx3 = *((const float4*)(xp + 24));
    }

    // scale pairs of this lane's four accumulator columns
    const int cA = (c0 + col0 + 2 * tl < n - 1) ? (c0 + col0 + 2 * tl) : (n - 2);
    const int cB = (c0 + col0 + 8 + 2 * tl < n - 1) ? (c0 + col0 + 8 + 2 * tl) : (n - 2);
    const __half* spA = ps + (size_t)cA;
    const __half* spB = ps + (size_t)cB;

#define STAGE_X                                                        \
    if (tid < 256) {                                                   \
        *dx0 = nx0;                                                    \
        *dx1 = nx1;                                                    \
        *dx2 = nx2;                                                    \
        *dx3 = nx3;                                                    \
    }
#define LOAD_X(OFF)                                                    \
    if (tid < 256) {                                                   \
        nx0 = *((const float4*)(xp + (OFF)));                          \
        nx1 = *((const float4*)(xp + (OFF) + 8));                      \
        nx2 = *((const float4*)(xp + (OFF) + 16));                     \
        nx3 = *((const float4*)(xp + (OFF) + 24));                     \
        xp += (OFF);                                                   \
    }
#define STAGE_W(W0, W1, W2, W3)                                        \
    {                                                                  \
        __half2 a0[4], a1[4], a2[4], a3[4];                            \
        dequant_one(W0, a0);                                           \
        dequant_one(W1, a1);                                           \
        dequant_one(W2, a2);                                           \
        dequant_one(W3, a3);                                           \
        *dw0 = *((float4*)a0);                                         \
        *dw1 = *((float4*)a1);                                         \
        *dw2 = *((float4*)a2);                                         \
        *dw3 = *((float4*)a3);                                         \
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
    for (int q = 0; q < KT / 16; ++q) {                                \
        wmma::load_matrix_sync(fa0, &sx[row0][q * 16], LDX);           \
        wmma::load_matrix_sync(fa1, &sx[row0 + 16][q * 16], LDX);      \
        wmma::load_matrix_sync(fb, &sw[col0][q * 16], LDX);            \
        wmma::mma_sync(accg0, fa0, fb, accg0);                         \
        wmma::mma_sync(accg1, fa1, fb, accg1);                         \
    }

    for (int t = 0; t + 1 < ntile; ++t) {
        STAGE_X
        LOAD_X(KT)
        STAGE_W(wc0, wc1, wc2, wc3)
        wc0 = wp0[wstep];
        wc1 = wp1[wstep];
        wc2 = wp2[wstep];
        wc3 = wp3[wstep];
        wp0 += wstep;
        wp1 += wstep;
        wp2 += wstep;
        wp3 += wstep;
        __syncthreads();
        MMA_TILE
        __syncthreads();
        FOLD
    }
    // ---- last tile: everything is already in registers
    STAGE_X
    STAGE_W(wc0, wc1, wc2, wc3)
    __syncthreads();
    MMA_TILE
    __syncthreads();
    FOLD
    __syncthreads();     // sx is reused as the epilogue scratch
#undef STAGE_X
#undef LOAD_X
#undef STAGE_W
#undef MMA_TILE
#undef FOLD

    // ---- epilogue: reuse the x staging as float scratch
    float* buf = reinterpret_cast<float*>(&sx[0][0]) + warp * 512;
    wmma::store_matrix_sync(buf, acc0, 16, wmma::mem_row_major);
    wmma::store_matrix_sync(buf + 256, acc1, 16, wmma::mem_row_major);
    __syncwarp();
    const int r = lane >> 1;
    const int c = (lane & 1) * 8;
    const int colb = c0 + col0 + c;
    __half2 o[4];
    __half* dst = y + (size_t)(row0 + r) * n + colb;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        o[j] = __floats2half2_rn(buf[r * 16 + c + 2 * j], buf[r * 16 + c + 2 * j + 1]);
    if (row0 + r < m) {
        if (colb + 8 <= n) {
            *((float4*)dst) = *((float4*)o);
        } else {
            const __half* oh = (const __half*)o;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (colb + j < n) dst[j] = oh[j];
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
        o[j] = __floats2half2_rn(buf[256 + r * 16 + c + 2 * j], buf[256 + r * 16 + c + 2 * j + 1]);
    if (row0 + 16 + r < m) {
        __half* dst1 = y + (size_t)(row0 + 16 + r) * n + colb;
        if (colb + 8 <= n) {
            *((float4*)dst1) = *((float4*)o);
        } else {
            const __half* oh = (const __half*)o;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (colb + j < n) dst1[j] = oh[j];
        }
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + CBLK - 1) / CBLK);
    w4a16_gemm_kernel<<<grid, NTHR, 0, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
