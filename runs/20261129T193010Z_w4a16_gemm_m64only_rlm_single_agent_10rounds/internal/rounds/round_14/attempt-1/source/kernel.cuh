
// W4A16 GEMM specialised for m=64, k=4096 (group 128), arbitrary n.
// 64x32 block tile (344 blocks over 142 SMs), 256 threads = 8 warps, one 16x16
// accumulator fragment per warp (4 row bands x 2 column bands).
//
// KEY CHANGE vs the hi/lo scheme: the weights are staged once, already scaled,
// as plain FP16 w = (q-8)*s, so ONE mma per k16 step is enough (the previous
// version needed two passes over hi/lo halves to stay exact).  This halves the
// HMMA count, the ldmatrix traffic and the weight staging.  The rounding error
// of w is <= 2^-11 relative, i.e. sum_k x*delta_w ~ 0.008 of the allowed
// sum_k |x*w|/1024 tolerance.
//
// The x tile is loaded with 8 threads per row x 16 B (coalesced, 2 passes over
// the 64 rows) instead of 4 threads per row x 32 B, which halves the L1 sectors.
// Operand staging is single buffered with one barrier per phase; the packed
// word and the x float4 are prefetched one tile ahead in registers.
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
#define KT   64
#define LDX  72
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
    __shared__ __align__(16) __half sw[CBLK][LDX];  // weights     [col][kk] = (q-8)*s

    const int c0   = blockIdx.x * CBLK;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (warp & 3) * 16;
    const int col0 = (warp >> 2) * 16;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    // ---- staging roles (clamped, so the loop stays branch free)
    const int sl   = tid & 31;                     // tile-local column
    const int dwr  = tid >> 5;                     // word row 0..7
    const int xr0  = tid >> 3;                     // x row 0..31
    const int xq   = (tid & 7) * 8;                // 0/8/16/.../56 halves
    const int dcol = (c0 + sl < n) ? (c0 + sl) : (n - 1);
    const int xr0c = (xr0 < m) ? xr0 : (m - 1);
    const int xr1c = (xr0 + 32 < m) ? (xr0 + 32) : (m - 1);

    float4* const dst_x0 = (float4*)&sx[xr0][xq];
    float4* const dst_x1 = (float4*)&sx[xr0 + 32][xq];
    float4* const dst_w  = (float4*)&sw[sl][dwr * 8];
    const __half* xp0 = x + (size_t)xr0c * k + xq;
    const __half* xp1 = x + (size_t)xr1c * k + xq;
    const unsigned int* wp = pw + (size_t)dwr * n + dcol;
    const __half* spp = ps + dcol;
    const int ntile = k / KT;

    unsigned int wpref = wp[0];
    float4 xnext0 = *((const float4*)(xp0));
    float4 xnext1 = *((const float4*)(xp1));

    __half2 s2 = __floats2half2_rn(0.f, 0.f);

    for (int t = 0; t < ntile; ++t) {
        const unsigned int wcur = wpref;
        const size_t step = (t + 1 < ntile) ? (size_t)8 * n : (size_t)0;
        wpref = wp[step];
        wp += step;

        *dst_x0 = xnext0;
        *dst_x1 = xnext1;
        const int xadv = (t + 1 < ntile) ? KT : 0;
        xnext0 = *((const float4*)(xp0 + xadv));
        xnext1 = *((const float4*)(xp1 + xadv));
        xp0 += KT;
        xp1 += KT;

        if ((t & 1) == 0) {                        // new 128-k group
            const __half s0 = *spp;
            spp += n;
            s2 = __halves2half2(s0, s0);
        }

        __half2 o[4];
        dequant_one(wcur, o);
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = __hmul2(o[j], s2);   // (q-8)*s
        *dst_w = *((float4*)o);
        __syncthreads();

#pragma unroll
        for (int q = 0; q < KT / 16; ++q) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &sx[row0][q * 16], LDX);
            wmma::load_matrix_sync(fb, &sw[col0][q * 16], LDX);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        __syncthreads();
    }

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
