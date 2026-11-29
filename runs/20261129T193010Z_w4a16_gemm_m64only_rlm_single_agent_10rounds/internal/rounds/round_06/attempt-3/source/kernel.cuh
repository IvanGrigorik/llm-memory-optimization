
// W4A16 GEMM specialised for m=64, k=4096 (group 128), arbitrary n.
// Tensor-core version with an exactness fix: each scaled weight is written as
// two FP16 halves (hi + lo) so the MMA sees ~22 bits of the scaled value. Both
// halves are accumulated into the same FP32 fragment, so the result is as
// accurate as the plain FP32 path while the tensor work stays negligible.
// Weights are repacked to [word][col] in prepare so column reads coalesce.
// A warp owns a 16-row band x 32 columns (2 fragments); a 256-thread block
// covers 64 rows x 64 columns.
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
#define NTHR 256

__device__ __forceinline__ __half2 h2_from_u32(unsigned int u) {
    return __halves2half2(__ushort_as_half((unsigned short)(u & 0xFFFFu)),
                          __ushort_as_half((unsigned short)(u >> 16)));
}

// out[j] = half2(nibble_j(A) - 8, nibble_j(B) - 8), exact in FP16.
__device__ __forceinline__ void dequant_pair(unsigned int A, unsigned int B, __half2* out) {
    const unsigned int C64 = 0x64646464u;
    const unsigned int Xa  = A & 0x0F0F0F0Fu;
    const unsigned int Xb  = B & 0x0F0F0F0Fu;
    const unsigned int Xah = (A >> 4) & 0x0F0F0F0Fu;
    const unsigned int Xbh = (B >> 4) & 0x0F0F0F0Fu;
    const unsigned int Pa0 = __byte_perm(Xa, C64, 0x4240);
    const unsigned int Pb0 = __byte_perm(Xb, C64, 0x4240);
    const unsigned int Pa1 = __byte_perm(Xa, C64, 0x4341);
    const unsigned int Pb1 = __byte_perm(Xb, C64, 0x4341);
    const unsigned int Qa0 = __byte_perm(Xah, C64, 0x4240);
    const unsigned int Qb0 = __byte_perm(Xbh, C64, 0x4240);
    const unsigned int Qa1 = __byte_perm(Xah, C64, 0x4341);
    const unsigned int Qb1 = __byte_perm(Xbh, C64, 0x4341);
    const __half2 M = __floats2half2_rn(1032.f, 1032.f);
    out[0] = __hsub2(h2_from_u32(__byte_perm(Pa0, Pb0, 0x5410)), M);
    out[4] = __hsub2(h2_from_u32(__byte_perm(Pa0, Pb0, 0x7632)), M);
    out[2] = __hsub2(h2_from_u32(__byte_perm(Pa1, Pb1, 0x5410)), M);
    out[6] = __hsub2(h2_from_u32(__byte_perm(Pa1, Pb1, 0x7632)), M);
    out[1] = __hsub2(h2_from_u32(__byte_perm(Qa0, Qb0, 0x5410)), M);
    out[5] = __hsub2(h2_from_u32(__byte_perm(Qa0, Qb0, 0x7632)), M);
    out[3] = __hsub2(h2_from_u32(__byte_perm(Qa1, Qb1, 0x5410)), M);
    out[7] = __hsub2(h2_from_u32(__byte_perm(Qa1, Qb1, 0x7632)), M);
}

using namespace nvcuda;

__global__ __launch_bounds__(NTHR) void w4a16_gemm_kernel(const __half* __restrict__ x,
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
    const int col0 = (warp >> 2) * 32;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);

    const int xr = tid >> 2, xq = tid & 3;
    const int dcp = tid & 31, dwi = tid >> 5;

    const int ntile = k / KT;
    for (int t = 0; t < ntile; ++t) {
        // ---- x tile
        {
            float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = v0;
            if (xr < m) {
                const __half* src = x + (size_t)xr * k + (size_t)t * KT + xq * 16;
                v0 = *((const float4*)(src));
                v1 = *((const float4*)(src + 8));
            }
            *((float4*)&sx[xr][xq * 16])     = v0;
            *((float4*)&sx[xr][xq * 16 + 8]) = v1;
        }
        // ---- weight tile: dequantise, scale, split into hi + lo
        {
            const int col = c0 + 2 * dcp;
            const int g   = (t * KT) / W4_GROUP;
            unsigned int A = 0u, B = 0u;
            __half2 s2 = __floats2half2_rn(0.f, 0.f);
            if (col < n)     A = pw[(size_t)(t * 8 + dwi) * n + col];
            if (col + 1 < n) B = pw[(size_t)(t * 8 + dwi) * n + col + 1];
            if (col + 1 < n) {
                s2 = *((const __half2*)(ps + (size_t)g * n + col));
            } else if (col < n) {
                s2 = __halves2half2(ps[(size_t)g * n + col], __ushort_as_half((unsigned short)0));
            }
            __half2 o[8];
            dequant_pair(A, B, o);
            const float sa = __half2float(__low2half(s2));
            const float sb = __half2float(__high2half(s2));
            __half2 hA[4], hB[4], lA[4], lB[4];
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                const float fa0 = __half2float(__low2half(o[j]))     * sa;
                const float fa1 = __half2float(__low2half(o[j + 1])) * sa;
                const float fb0 = __half2float(__high2half(o[j]))     * sb;
                const float fb1 = __half2float(__high2half(o[j + 1])) * sb;
                const __half ha0 = __float2half_rn(fa0), ha1 = __float2half_rn(fa1);
                const __half hb0 = __float2half_rn(fb0), hb1 = __float2half_rn(fb1);
                hA[j >> 1] = __halves2half2(ha0, ha1);
                hB[j >> 1] = __halves2half2(hb0, hb1);
                lA[j >> 1] = __halves2half2(__float2half_rn(fa0 - __half2float(ha0)),
                                            __float2half_rn(fa1 - __half2float(ha1)));
                lB[j >> 1] = __halves2half2(__float2half_rn(fb0 - __half2float(hb0)),
                                            __float2half_rn(fb1 - __half2float(hb1)));
            }
            const int kk0 = dwi * 8;
            *((float4*)&swh[2 * dcp][kk0])     = *((float4*)hA);
            *((float4*)&swh[2 * dcp + 1][kk0]) = *((float4*)hB);
            *((float4*)&swl[2 * dcp][kk0])     = *((float4*)lA);
            *((float4*)&swl[2 * dcp + 1][kk0]) = *((float4*)lB);
        }
        __syncthreads();

        // ---- tensor cores: hi and lo passes share the FP32 accumulator
#pragma unroll
        for (int q = 0; q < KT / 16; ++q) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, &sx[row0][q * 16], LDX);
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, &swh[col0 + nt * 16][q * 16], LDX);
                wmma::mma_sync(acc[nt], fa, fb, acc[nt]);
                wmma::load_matrix_sync(fb, &swl[col0 + nt * 16][q * 16], LDX);
                wmma::mma_sync(acc[nt], fa, fb, acc[nt]);
            }
        }
        __syncthreads();
    }

    // ---- epilogue: reuse the lo tile as float staging
    __syncthreads();
    float* epi = reinterpret_cast<float*>(&swl[0][0]);
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        float* buf = epi + warp * 256;
        wmma::store_matrix_sync(buf, acc[nt], 16, wmma::mem_row_major);
        __syncwarp();
        const int r = lane >> 1;
        const int c = (lane & 1) * 8;
        const int row = row0 + r;
        const int colb = c0 + col0 + nt * 16 + c;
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
        __syncwarp();
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + CBLK - 1) / CBLK);
    w4a16_gemm_kernel<<<grid, NTHR, 0, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
