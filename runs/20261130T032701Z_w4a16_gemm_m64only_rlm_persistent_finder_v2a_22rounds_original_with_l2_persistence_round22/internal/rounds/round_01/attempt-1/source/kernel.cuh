
// W4A16 GEMM for m=64, n=11008, k=4096 (FP16 x, int4 weights, one FP16 scale per 128 k).
// Only this file is editable.
//
// Round 1 changes:
//   * prepare_w4a16_weights repacks both tensors k-major, so a warp reading 32 neighbouring
//     columns at one k-chunk touches one contiguous 512 B block (fully coalesced 128-bit loads).
//   * main kernel: blocked warp tile. Each block owns 16 rows x 64 columns and walks k in
//     chunks of 64; weights are streamed once per (row-tile, column-tile) from global into
//     registers, dequantised with the fp16 "magic number" lop3 trick, and reused over all 16
//     rows; x is staged once per block into shared memory as fp32 and read back as broadcasts.
//   * fp32 group accumulators so the fp16 scale is applied once per 128 k (no fp16 rounding).
//   * one-chunk software prefetch for both the x tile (registers -> shared) and the weight words.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k

namespace w4g {

constexpr int M_DIM = 64;   // rows (fixed)
constexpr int K_DIM = 4096; // reduction length (fixed)

constexpr int CT   = 64;    // columns per block  (2 per lane)
constexpr int BM   = 16;    // rows per block
constexpr int RT   = 16;    // rows per thread
constexpr int NT   = 32;    // one warp per block
constexpr int CHUNK = 64;   // k values per pipeline stage (8 weight words, 2 uint4 per column)
constexpr int NCHUNK = K_DIM / CHUNK;      // 64
constexpr int WORDS  = CHUNK / 8;          // 8
constexpr int XS     = CHUNK + 4;          // padded shared row stride, in floats
constexpr int NG     = K_DIM / W4_GROUP;   // 32 scale groups

// ---------------------------------------------------------------- repack (untimed)

__global__ void repack_w_kernel(const unsigned int* __restrict__ qweight, unsigned int* __restrict__ packed_w,
                                int n, int g32) {
    const int c = blockIdx.y;
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= g32) return;
    // one uint4 == 4 consecutive k-words == 32 k values of one column
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(qweight + (std::size_t)c * (std::size_t)g32 * 4) + g);
    reinterpret_cast<uint4*>(packed_w)[(std::size_t)g * n + c] = v;  // strided write, runs once
}

__global__ void repack_s_kernel(const __half* __restrict__ scales, __half* __restrict__ packed_s, int n, int ng) {
    const int c = blockIdx.y;
    const int gg = blockIdx.x * blockDim.x + threadIdx.x;
    if (gg >= ng) return;
    packed_s[(std::size_t)gg * n + c] = scales[(std::size_t)c * ng + gg];
}

// ---------------------------------------------------------------- helpers

#define SPREAD(v, t) asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t) : "r"(v), "r"(0x000F000Fu), "r"(0x64006400u))

// 8 packed nibbles -> 8 floats (nibble-8); w[i] belongs to k = 8*word + i.
__device__ __forceinline__ void dq_word(unsigned int q, float* w) {
    unsigned int h0, h1, h2, h3;
    SPREAD(q,       h0);   // half2(1024+n0, 1024+n4)
    SPREAD(q >> 4,  h1);   // half2(1024+n1, 1024+n5)
    SPREAD(q >> 8,  h2);   // half2(1024+n2, 1024+n6)
    SPREAD(q >> 12, h3);   // half2(1024+n3, 1024+n7)
    const __half2 off = __float2half2_rn(1032.0f);  // exact: 1032 is representable, result is n-8
    __half2 a = __hsub2(__halves2half2(__ushort_as_half((unsigned short)h0),
                                       __ushort_as_half((unsigned short)(h0 >> 16))), off);
    __half2 b = __hsub2(__halves2half2(__ushort_as_half((unsigned short)h1),
                                       __ushort_as_half((unsigned short)(h1 >> 16))), off);
    __half2 c = __hsub2(__halves2half2(__ushort_as_half((unsigned short)h2),
                                       __ushort_as_half((unsigned short)(h2 >> 16))), off);
    __half2 d = __hsub2(__halves2half2(__ushort_as_half((unsigned short)h3),
                                       __ushort_as_half((unsigned short)(h3 >> 16))), off);
    w[0] = __low2float(a);  w[4] = __high2float(a);
    w[1] = __low2float(b);  w[5] = __high2float(b);
    w[2] = __low2float(c);  w[6] = __high2float(c);
    w[3] = __low2float(d);  w[7] = __high2float(d);
}

// 8 halves -> 8 floats in shared memory (two 16 B stores)
__device__ __forceinline__ void cvt_store(float* dst, const uint4& v) {
    __half2 h0 = __halves2half2(__ushort_as_half((unsigned short)v.x), __ushort_as_half((unsigned short)(v.x >> 16)));
    __half2 h1 = __halves2half2(__ushort_as_half((unsigned short)v.y), __ushort_as_half((unsigned short)(v.y >> 16)));
    __half2 h2 = __halves2half2(__ushort_as_half((unsigned short)v.z), __ushort_as_half((unsigned short)(v.z >> 16)));
    __half2 h3 = __halves2half2(__ushort_as_half((unsigned short)v.w), __ushort_as_half((unsigned short)(v.w >> 16)));
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    const float2 f2 = __half22float2(h2);
    const float2 f3 = __half22float2(h3);
    *reinterpret_cast<float4*>(dst)     = make_float4(f0.x, f0.y, f1.x, f1.y);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(f2.x, f2.y, f3.x, f3.y);
}

// ---------------------------------------------------------------- main kernel

__global__ __launch_bounds__(NT) void w4a16_gemm_kernel(const __half* __restrict__ x,
                                                        const unsigned int* __restrict__ packed_w,
                                                        const __half* __restrict__ packed_s,
                                                        __half* __restrict__ y, int n, int k) {
    __shared__ float xs[2][BM][XS];

    const int lane = threadIdx.x;
    const int colA = blockIdx.x * CT + lane;        // columns  c0 + 0..31
    const int colB = colA + 32;                     // columns  c0 + 32..63
    const int row0 = blockIdx.y * BM;
    const int xr   = lane & 15;                     // row this lane stages
    const int xk   = (lane >> 4) * 8;               // 0 or 8

    const std::size_t ns = (std::size_t)n;
    const uint4* __restrict__ pw4 = reinterpret_cast<const uint4*>(packed_w);
    const __half* __restrict__ ps = packed_s;
    const bool okA = (colA < n);
    const bool okB = (colB < n);

    float acc[RT][2], gacc[RT][2];
#pragma unroll
    for (int r = 0; r < RT; ++r) {
        acc[r][0] = 0.f;  acc[r][1] = 0.f;
        gacc[r][0] = 0.f; gacc[r][1] = 0.f;
    }

    const __half* xp = x + (std::size_t)(row0 + xr) * k + xk;

    // stage chunk 0 and prefetch its weights
    cvt_store(&xs[0][xr][xk],      *reinterpret_cast<const uint4*>(xp));
    cvt_store(&xs[0][xr][xk + 16], *reinterpret_cast<const uint4*>(xp + 16));
    cvt_store(&xs[0][xr][xk + 32], *reinterpret_cast<const uint4*>(xp + 32));
    cvt_store(&xs[0][xr][xk + 48], *reinterpret_cast<const uint4*>(xp + 48));

    uint4 qA0 = okA ? __ldg(&pw4[colA])       : make_uint4(0, 0, 0, 0);
    uint4 qA1 = okA ? __ldg(&pw4[ns + colA])  : make_uint4(0, 0, 0, 0);
    uint4 qB0 = okB ? __ldg(&pw4[colB])       : make_uint4(0, 0, 0, 0);
    uint4 qB1 = okB ? __ldg(&pw4[ns + colB])  : make_uint4(0, 0, 0, 0);
    __syncwarp();

    int g = 0;
#pragma unroll 1
    for (int gg = 0; gg < NG; ++gg) {
        const float sA = okA ? __half2float(ps[gg * ns + colA]) : 0.f;
        const float sB = okB ? __half2float(ps[gg * ns + colB]) : 0.f;
#pragma unroll 1
        for (int t = 0; t < 2; ++t, ++g) {
            const int buf = g & 1;
            const bool nx = (g + 1 < NCHUNK);

            // ---- prefetch stage g+1 (x into registers, weights into registers) ----
            uint4 na = make_uint4(0, 0, 0, 0), nb = na, nc = na, nd = na;
            uint4 nA0 = na, nA1 = na, nB0 = na, nB1 = na;
            if (nx) {
                const __half* p = xp + (std::size_t)(g + 1) * CHUNK;
                na = *reinterpret_cast<const uint4*>(p);
                nb = *reinterpret_cast<const uint4*>(p + 16);
                nc = *reinterpret_cast<const uint4*>(p + 32);
                nd = *reinterpret_cast<const uint4*>(p + 48);
                const std::size_t base = (std::size_t)(g + 1) * 2 * ns;
                if (okA) { nA0 = __ldg(&pw4[base + colA]); nA1 = __ldg(&pw4[base + ns + colA]); }
                if (okB) { nB0 = __ldg(&pw4[base + colB]); nB1 = __ldg(&pw4[base + ns + colB]); }
            }

            unsigned int wqa[WORDS], wqb[WORDS];
            wqa[0] = qA0.x; wqa[1] = qA0.y; wqa[2] = qA0.z; wqa[3] = qA0.w;
            wqa[4] = qA1.x; wqa[5] = qA1.y; wqa[6] = qA1.z; wqa[7] = qA1.w;
            wqb[0] = qB0.x; wqb[1] = qB0.y; wqb[2] = qB0.z; wqb[3] = qB0.w;
            wqb[4] = qB1.x; wqb[5] = qB1.y; wqb[6] = qB1.z; wqb[7] = qB1.w;

            // ---- compute stage g ----
#pragma unroll
            for (int j = 0; j < WORDS; ++j) {
                float wa[8], wb[8];
                dq_word(wqa[j], wa);
                dq_word(wqb[j], wb);
#pragma unroll
                for (int r = 0; r < RT; ++r) {
                    const float4 xa = *reinterpret_cast<const float4*>(&xs[buf][r][8 * j]);
                    const float4 xb = *reinterpret_cast<const float4*>(&xs[buf][r][8 * j + 4]);
                    gacc[r][0] = fmaf(xa.x, wa[0], gacc[r][0]);
                    gacc[r][1] = fmaf(xa.x, wb[0], gacc[r][1]);
                    gacc[r][0] = fmaf(xa.y, wa[1], gacc[r][0]);
                    gacc[r][1] = fmaf(xa.y, wb[1], gacc[r][1]);
                    gacc[r][0] = fmaf(xa.z, wa[2], gacc[r][0]);
                    gacc[r][1] = fmaf(xa.z, wb[2], gacc[r][1]);
                    gacc[r][0] = fmaf(xa.w, wa[3], gacc[r][0]);
                    gacc[r][1] = fmaf(xa.w, wb[3], gacc[r][1]);
                    gacc[r][0] = fmaf(xb.x, wa[4], gacc[r][0]);
                    gacc[r][1] = fmaf(xb.x, wb[4], gacc[r][1]);
                    gacc[r][0] = fmaf(xb.y, wa[5], gacc[r][0]);
                    gacc[r][1] = fmaf(xb.y, wb[5], gacc[r][1]);
                    gacc[r][0] = fmaf(xb.z, wa[6], gacc[r][0]);
                    gacc[r][1] = fmaf(xb.z, wb[6], gacc[r][1]);
                    gacc[r][0] = fmaf(xb.w, wa[7], gacc[r][0]);
                    gacc[r][1] = fmaf(xb.w, wb[7], gacc[r][1]);
                }
            }

            // ---- commit the prefetched x tile into the other shared buffer ----
            if (nx) {
                cvt_store(&xs[buf ^ 1][xr][xk],      na);
                cvt_store(&xs[buf ^ 1][xr][xk + 16], nb);
                cvt_store(&xs[buf ^ 1][xr][xk + 32], nc);
                cvt_store(&xs[buf ^ 1][xr][xk + 48], nd);
            }
            qA0 = nA0; qA1 = nA1; qB0 = nB0; qB1 = nB1;
            __syncwarp();
        }
        // fold the 128-k group with its scale (fp32, exact)
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            acc[r][0] = fmaf(sA, gacc[r][0], acc[r][0]);  gacc[r][0] = 0.f;
            acc[r][1] = fmaf(sB, gacc[r][1], acc[r][1]);  gacc[r][1] = 0.f;
        }
    }

#pragma unroll
    for (int r = 0; r < RT; ++r) {
        const std::size_t row = (std::size_t)(row0 + r) * ns;
        if (okA) y[row + colA] = __float2half_rn(acc[r][0]);
        if (okB) y[row + colB] = __float2half_rn(acc[r][1]);
    }
    (void)k;
}

}  // namespace w4g

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int g32 = k / 32;              // uint4 groups per column
    const int ng = k / W4_GROUP;         // scale groups per column
    const dim3 gw((g32 + 63) / 64, n);
    w4g::repack_w_kernel<<<gw, 64, 0, stream>>>(qweight, packed_w, n, g32);
    const dim3 gs((ng + 63) / 64, n);
    w4g::repack_s_kernel<<<gs, 64, 0, stream>>>(scales, packed_s, n, ng);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + w4g::CT - 1) / w4g::CT, w4g::M_DIM / w4g::BM);
    w4g::w4a16_gemm_kernel<<<grid, w4g::NT, 0, stream>>>(x, packed_w, packed_s, y, n, k);
    (void)m;
}
