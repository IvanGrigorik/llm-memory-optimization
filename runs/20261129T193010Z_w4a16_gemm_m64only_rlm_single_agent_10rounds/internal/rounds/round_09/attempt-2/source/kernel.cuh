
// W4A16 GEMM specialised for m=64, k=4096 (group 128), arbitrary n.
// Tensor-core version: 512 threads = 16 warps, each owning one 16x16
// accumulator fragment; a block covers 64 rows x 64 columns.
//
// Exactness: the per-128-k scale is split s = s_h + s_l with s_h keeping the top
// 8 mantissa bits, so (q-8)*s_h needs <=11 bits and (q-8)*s_l <=6 - both exact
// in FP16, and the two MMA passes reproduce the plain FP32 result.
//
// Address arithmetic is hoisted out of the k loop and every bounds check is
// replaced by index clamping (out-of-range rows/columns read valid data and are
// simply never stored), which removes the per-tile predication and IMAD/IADD3
// traffic that dominated the SASS. The scale split is recomputed once per
// 128-k group instead of once per tile.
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

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int nw = k / 8, ng = k / W4_GROUP;
    const long long tot = (long long)nw * n;
    const int threads = 256;
    int blocks = (int)((tot + threads - 1) / threads);
    if (blocks > 4096) blocks = 4096;
    if (blocks < 1) blocks = 1;
    w4a16_repack_kernel<<<blocks, threads, 0, stream>>>(qweight, scales, packed_w, packed_s, n, nw, ng);
}

#define CBLK 64
#define KT   64
#define LDX  72
#define NTHR 512

__device__ __forceinline__ __half2 h2_from_u32(unsigned int u) {
    return __halves2half2(__ushort_as_half((unsigned short)(u & 0xFFFFu)),
                          __ushort_as_half((unsigned short)(u >> 16)));
}

// Single column: out[j] = half2(v[2j], v[2j+1]) with v = nibble - 8, exact.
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

__global__ __launch_bounds__(NTHR, 2) void w4a16_gemm_kernel(const __half* __restrict__ x,
                                                             const unsigned int* __restrict__ pw,
                                                             const __half* __restrict__ ps,
                                                             __half* __restrict__ y, int m, int n, int k) {
    __shared__ __align__(32) __half sx[64][LDX];    // x tile      [row][kk]
    __shared__ __align__(32) __half swh[64][LDX];   // weights hi  [col][kk]
    __shared__ __align__(32) __half swl[64][LDX];   // weights lo  [col][kk]

    const int c0   = blockIdx.x * CBLK;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (warp & 3) * 16;
    const int col0 = (warp >> 2) * 16;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    // staging roles, clamped so no per-iteration bounds check is needed
    const int sl = tid & 63;                       // tile-local column
    const int dwi = tid >> 6;                      // word row 0..7
    const int xr = (tid >> 3 < m) ? (tid >> 3) : (m - 1);
    const int xq = tid & 7;
    const int dcol = (c0 + sl < n) ? (c0 + sl) : (n - 1);

    float4* const dst_x = (float4*)&sx[xr][xq * 8];
    float4* const dst_h = (float4*)&swh[sl][dwi * 8];
    float4* const dst_l = (float4*)&swl[sl][dwi * 8];
    const __half* xp = x + (size_t)xr * k + xq * 8;             // += KT
    const unsigned int* wp = pw + (size_t)dwi * n + dcol;       // += 8*n
    const __half* spp = ps + dcol;                              // += n per group
    const int ntile = k / KT;

    unsigned int wpref = wp[0];

    __half2 s_h = __floats2half2_rn(0.f, 0.f), s_l = s_h;
    __half2 M8h = s_h, M8l = s_h;

    for (int t = 0; t < ntile; ++t) {
        const unsigned int wcur = wpref;
        const size_t step = (t + 1 < ntile) ? (size_t)8 * n : (size_t)0;
        wpref = wp[step];
        wp += step;

        *dst_x = *((const float4*)(xp));
        xp += KT;

        if ((t & 1) == 0) {                        // new 128-k group
            const __half s0 = *spp;
            spp += n;
            const __half2 s2 = __halves2half2(s0, s0);
            const unsigned int sb = *reinterpret_cast<const unsigned int*>(&s2);
            const unsigned int shb = sb & 0xFFF8FFF8u;
            s_h = *reinterpret_cast<const __half2*>(&shb);
            s_l = __hsub2(s2, s_h);
            M8h = __floats2half2_rn(-8.f * __half2float(__low2half(s_h)),
                                    -8.f * __half2float(__high2half(s_h)));
            M8l = __floats2half2_rn(-8.f * __half2float(__low2half(s_l)),
                                    -8.f * __half2float(__high2half(s_l)));
        }

        __half2 o[4];
        dequant_one(wcur, o);
        __half2 hh[4], ll[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __half2 p = __hadd2(o[j], __floats2half2_rn(8.f, 8.f));  // undo the -8
            hh[j] = __hfma2(p, s_h, M8h);              // (q-8)*s_h, exact
            ll[j] = __hfma2(p, s_l, M8l);              // (q-8)*s_l, exact
        }
        *dst_h = *((float4*)hh);
        *dst_l = *((float4*)ll);
        __syncthreads();

#pragma unroll
        for (int q = 0; q < KT / 16; ++q) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
            wmma::load_matrix_sync(fa, &sx[row0][q * 16], LDX);
            wmma::load_matrix_sync(fb, &swh[col0][q * 16], LDX);
            wmma::mma_sync(acc, fa, fb, acc);
            wmma::load_matrix_sync(fb, &swl[col0][q * 16], LDX);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        __syncthreads();
    }

    // ---- epilogue: reuse the hi tile as float staging
    __syncthreads();
    float* buf = reinterpret_cast<float*>(&swh[0][0]) + warp * 256;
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
