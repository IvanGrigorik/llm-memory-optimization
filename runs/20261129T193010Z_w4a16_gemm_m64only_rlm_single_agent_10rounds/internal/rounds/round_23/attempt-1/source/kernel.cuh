
// W4A16 GEMM specialised for m=64, k=4096 (group 128), arbitrary n.
// 80-column block tile: n=11008 gives exactly 138 blocks, one per SM.
// 256 threads = 8 warps; k tile = a whole 128-k group.
//
// The kernel is limited by the shared-memory pipe, and ldmatrix traffic is
// 256/cols + 256/rows bytes per output element of a warp's tile.  So each warp
// now owns 16 rows x 80 columns (five 16x16 accumulators that all share the one
// A fragment): 256/80 + 256/16 = 19.2 B/output instead of 32, i.e. 40% less
// shared traffic.  With only 8 warps the k range of each group is split two
// ways (warps 0-3 take k16 steps 0-3, warps 4-7 steps 4-7) so the block keeps
// 8 warps each with five independent mma chains; the two k-halves are summed
// once in the epilogue through the (then free) weight staging buffer.
//
// Exact with one mma per k16: weights are staged as the exact integers (q-8)
// and a group accumulator is folded into the total every 128 k with the exact
// FP16->FP32 group scale:
//     y[r][c] = sum_g s[c][g] * sum_{k in g} x[r][k]*(q[c][k]-8)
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
#define NTHR 256
#define NB   5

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
    const int split = warp >> 2;                    // which half of the group's k16 steps
    const int row0  = (warp & 3) * 16;              // 16 rows per warp
    const int tl    = lane & 3;                     // accumulator column pair

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[NB], accg[NB];
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        wmma::fill_fragment(acc[b], 0.0f);
        wmma::fill_fragment(accg[b], 0.0f);
    }

    // ---- staging roles: thread owns word offset wj of columns wcg + 16*p
    const int wj  = tid & 15;                       // word row 0..15 of the group
    const int wcg = tid >> 4;                       // 0..15
    const int dcol = (c0 + wcg < n) ? (c0 + wcg) : (n - 1);
    // x staging: 16 threads per row (16 rows per pass, 4 passes)
    const int xr0 = tid >> 4;                       // 0..15 (+16 per pass)
    const int xj  = (tid & 15) * 8;                 // 0/8/.../120 halves

    float4* const dw = (float4*)&sw[wcg][wj * 8];   // += 16 columns per pass
    const unsigned int* wpp = pw + (size_t)wj * n + dcol;   // += n per group
    const long wstep = 16L * n;

    float4* const dx0 = (float4*)&sx[xr0][xj];      // += 16 rows per pass
    const int xrc0 = (xr0 < m) ? xr0 : (m - 1);
    const __half* xp = x + (size_t)xrc0 * k + xj;   // += KT halves per group

    // scale column base of this lane inside a band; group index tracked by g_
    int g_ = 0;
    const int ntile = k / KT;

    unsigned int wpf[NB];
#pragma unroll
    for (int p = 0; p < NB; ++p) wpf[p] = wpp[p * 16];
    float4 nx[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) nx[p] = *((const float4*)(xp + p * 16 * k));

#define STAGE_X                                                        \
    _Pragma("unroll")                                                  \
    for (int p = 0; p < 4; ++p) *(dx0 + p * 16 * (LDX / 8)) = nx[p];
#define LOAD_X(OFF)                                                    \
    _Pragma("unroll")                                                  \
    for (int p = 0; p < 4; ++p) nx[p] = *((const float4*)(xp + (OFF) + p * 16 * k)); \
    xp += (OFF);
#define STAGE_W(W)                                                     \
    {                                                                  \
        __half2 o[4];                                                  \
        dequant_one(W, o);                                             \
        *(dw + (p_) * 16 * (LDX / 8)) = *((float4*)o);                 \
    }
#define FOLD                                                           \
    {                                                                  \
        _Pragma("unroll")                                              \
        for (int b = 0; b < NB; ++b) {                                 \
            const int qa = (c0 + 16 * b + 2 * tl < n - 1) ? (c0 + 16 * b + 2 * tl) : (n - 2); \
            const float2 sA = __half22float2(*((const __half2*)(ps + (size_t)qa + (size_t)g_ * n))); \
            const float2 sB = __half22float2(*((const __half2*)(ps + (size_t)qa + 8 + (size_t)g_ * n))); \
            acc[b].x[0] += sA.x * accg[b].x[0];                         \
            acc[b].x[1] += sA.y * accg[b].x[1];                         \
            acc[b].x[2] += sA.x * accg[b].x[2];                         \
            acc[b].x[3] += sA.y * accg[b].x[3];                         \
            acc[b].x[4] += sB.x * accg[b].x[4];                         \
            acc[b].x[5] += sB.y * accg[b].x[5];                         \
            acc[b].x[6] += sB.x * accg[b].x[6];                         \
            acc[b].x[7] += sB.y * accg[b].x[7];                         \
            accg[b].x[0] = 0.f; accg[b].x[1] = 0.f; accg[b].x[2] = 0.f; accg[b].x[3] = 0.f; \
            accg[b].x[4] = 0.f; accg[b].x[5] = 0.f; accg[b].x[6] = 0.f; accg[b].x[7] = 0.f; \
        }                                                              \
        ++g_;                                                          \
    }
#define MMA_TILE                                                       \
    _Pragma("unroll")                                                  \
    for (int q = 0; q < 4; ++q) {                                      \
        const int kk = (split * 4 + q) * 16;                           \
        wmma::load_matrix_sync(fa, &sx[row0][kk], LDX);                \
        _Pragma("unroll")                                              \
        for (int b = 0; b < NB; ++b) {                                 \
            wmma::load_matrix_sync(fb, &sw[b * 16][kk], LDX);          \
            wmma::mma_sync(accg[b], fa, fb, accg[b]);                  \
        }                                                              \
    }

    for (int t = 0; t + 1 < ntile; ++t) {
        STAGE_X
        LOAD_X(KT)
#pragma unroll
        for (int p_ = 0; p_ < NB; ++p_) STAGE_W(wpf[p_])
        wpp += wstep;
#pragma unroll
        for (int p = 0; p < NB; ++p) wpf[p] = wpp[p * 16];
        __syncthreads();
        MMA_TILE
        __syncthreads();
        FOLD
    }
    // ---- last tile: everything is already in registers
    STAGE_X
#pragma unroll
    for (int p_ = 0; p_ < NB; ++p_) STAGE_W(wpf[p_])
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

    // ---- epilogue: warps 4-7 publish their partial, warps 0-3 add and store
    float* buf = reinterpret_cast<float*>(&sw[0][0]);
    if (split == 1) {
        float* b = buf + (warp - 4) * NB * 256;
#pragma unroll
        for (int band = 0; band < NB; ++band)
            wmma::store_matrix_sync(b + band * 256, acc[band], 16, wmma::mem_row_major);
    }
    __syncthreads();
    if (split == 0) {
        const float* b = buf + warp * NB * 256;
        const int r  = lane >> 2;
        const int cc = (lane & 3) * 2;
#pragma unroll
        for (int band = 0; band < NB; ++band) {
            const float* bb = b + band * 256;
            const int colb = c0 + band * 16 + cc;
#pragma unroll
            for (int ro = 0; ro < 2; ++ro) {
                const int rw = row0 + r + ro * 8;
                if (rw >= m) continue;
                __half* dst = y + (size_t)rw * n;
#pragma unroll
                for (int g2 = 0; g2 < 2; ++g2) {
                    const int idx = 4 * g2 + 2 * ro;
                    const int e = (r + ro * 8) * 16 + cc + 8 * g2;
                    const __half2 o = __floats2half2_rn(acc[band].x[idx] + bb[e],
                                                        acc[band].x[idx + 1] + bb[e + 1]);
                    const int ccol = colb + 8 * g2;
                    if (ccol + 2 <= n) {
                        *((__half2*)(dst + ccol)) = o;
                    } else if (ccol < n) {
                        dst[ccol] = __low2half(o);
                    }
                }
            }
        }
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + CBLK - 1) / CBLK);
    w4a16_gemm_kernel<<<grid, NTHR, 0, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
