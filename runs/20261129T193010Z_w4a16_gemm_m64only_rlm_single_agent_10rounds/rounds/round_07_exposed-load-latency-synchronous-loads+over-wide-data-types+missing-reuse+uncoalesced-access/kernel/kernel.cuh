
// W4A16 GEMM specialised for m=64, k=4096 (group 128), arbitrary n.
// Tensor-core version. Per 64-wide k tile the block dequantises its 64 columns
// of nibbles to FP16 in shared memory and runs WMMA m16n16k16 FP16->FP32 MMAs.
//
// Exactness: the per-128-k scale is split as s = s_h + s_l, where s_h keeps the
// top 8 mantissa bits of s. (q-8)*s_h needs at most 11 bits and (q-8)*s_l at
// most 6, so both products are *exact* in FP16 and the two MMA passes reproduce
// the plain FP32 result to within FP32 accumulation error.
//
// The packed words for the next tile are prefetched into registers while the
// current tile is dequantised and multiplied, so the global load latency is
// covered. Weights are repacked to [word][col] in prepare so column reads
// coalesce (and are fetched as one 64-bit load per thread).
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
    const int dcol = c0 + 2 * dcp;                 // even column, always < n when n even
    const bool pair_ok = (dcol + 1 < n);
    const size_t doff = (size_t)dwi * n + dcol;    // + t*8*n per tile

    const int ntile = k / KT;

    // prefetch the packed words of tile 0
    uint2 wpref;
    wpref.x = (dcol < n) ? pw[doff] : 0u;
    wpref.y = pair_ok ? pw[doff + 1] : 0u;

    for (int t = 0; t < ntile; ++t) {
        const uint2 wcur = wpref;
        if (t + 1 < ntile) {
            const size_t off = doff + (size_t)(t + 1) * 8 * n;
            wpref.x = (dcol < n) ? pw[off] : 0u;
            wpref.y = pair_ok ? pw[off + 1] : 0u;
        }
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
        // ---- weight tile: dequantise, then split the scale into s_h + s_l
        {
            const int g = (t * KT) / W4_GROUP;
            __half2 s2 = __floats2half2_rn(0.f, 0.f);
            if (pair_ok) s2 = *((const __half2*)(ps + (size_t)g * n + dcol));
            else if (dcol < n) s2 = __halves2half2(ps[(size_t)g * n + dcol],
                                                   __ushort_as_half((unsigned short)0));
            const unsigned int sb = *reinterpret_cast<const unsigned int*>(&s2);
            const unsigned int shb = sb & 0xFFF8FFF8u;
            const __half2 s_h = *reinterpret_cast<const __half2*>(&shb);
            const __half2 s_l = __hsub2(s2, s_h);

            __half2 o[8];
            dequant_pair(wcur.x, wcur.y, o);
            __half2 hA[4], hB[4], lA[4], lB[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const __half2 p0 = __hmul2(o[2 * j], s_h);
                const __half2 p1 = __hmul2(o[2 * j + 1], s_h);
                hA[j] = __halves2half2(__low2half(p0), __low2half(p1));
                hB[j] = __halves2half2(__high2half(p0), __high2half(p1));
                const __half2 q0 = __hmul2(o[2 * j], s_l);
                const __half2 q1 = __hmul2(o[2 * j + 1], s_l);
                lA[j] = __halves2half2(__low2half(q0), __low2half(q1));
                lB[j] = __halves2half2(__high2half(q0), __high2half(q1));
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
