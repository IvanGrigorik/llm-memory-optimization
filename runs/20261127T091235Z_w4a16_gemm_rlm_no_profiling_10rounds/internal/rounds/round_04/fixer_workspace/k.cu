
// W4A16 GEMM (4-bit weights, FP16 x, FP16 y, one FP16 scale per 128 k). Only this file is editable.
// Round 4, built on round 0. Applied strategies:
//  * Uncoalesced access: a block covers BM (4 or 8) output rows, so the 32 lanes of a warp read 32 consecutive
//    columns at the same k word -> one contiguous 128 B run per weight load, instead of the baseline's 4 B word per
//    lane scattered over 4 KB of weight rows. Leftover rows of a row tile are always masked, never read out of bounds.
//  * Missing reuse: the block's rows of x are staged once per k tile in padded shared memory and reused by all
//    256 (resp. 512) output columns of the block, so x traffic drops by n/BN.
//  * Unvectorized loads: x is staged with 16 B uint4 loads/stores, each lane reads one 16 B int4 weight window
//    (4 k-words = 32 weights of one column, exactly one 128-weight scale group) and y is written with 8 B __half2
//    stores. The nibbles of a word become 8 bytes (low nibble first) and the dot products run through __dp4a against
//    the packed half pairs of shared x (x values are exact integers, so int32 accumulation is exact).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k
constexpr int THREADS = 256;

// nibbles 0..3 of w -> 4 bytes, byte j = nibble j
__device__ __forceinline__ unsigned int nibs_lo(unsigned int w) {
    return __byte_perm(w, w, 0x6420) & 0x00ff00ffu;
}
// nibbles 4..7 of w -> 4 bytes, byte j = nibble 4 + j
__device__ __forceinline__ unsigned int nibs_hi(unsigned int w) {
    return __byte_perm(w, w, 0x7531) & 0x00ff00ffu;
}

// BN = output columns per block, BM = output rows per block, BK = k values staged per tile (one scale group),
// WPT = warps that cooperate on one 32-column group (they split the staging of the tile).
template <int BM, int BN, int BK, int WPT>
__global__ void __launch_bounds__(THREADS) w4a16_gemm_kernel(const __half* __restrict__ x,
                                                             const unsigned int* __restrict__ W,
                                                             const __half* __restrict__ S,
                                                             __half* __restrict__ y, int m, int n, int k) {
    constexpr int PAD = 8;                      // shared x row padding (halves) against bank conflicts
    constexpr int KWC = BK / 8;                 // k words (8 weights) per tile
    constexpr int HPR = (BK + PAD) / 2;         // packed half pairs per shared x row
    __shared__ __half sx[BM][BK + PAD];
    const unsigned int* sp32 = reinterpret_cast<const unsigned int*>(&sx[0][0]);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gi = warp / WPT;                  // 32-column group fed by this warp
    const int part = warp - gi * WPT;           // k-part of the tile staged by this warp
    const int col = blockIdx.x * BN + gi * 32 + lane;
    const int row0 = blockIdx.y * BM;
    const int nrow = min(BM, m - row0);
    const int kwords = k >> 3;

    const unsigned int* wp = W + static_cast<std::size_t>(col) * kwords;
    const __half* sps = S + static_cast<std::size_t>(col) * (k / W4_GROUP);

    float4 acc[4];                              // 4 columns x 4 rows of y in FP32
#pragma unroll
    for (int r = 0; r < 4; ++r) acc[r] = make_float4(0.f, 0.f, 0.f, 0.f);

    for (int k0 = 0; k0 < k; k0 += BK) {
        // stage BM x BK halves of x: 16 B per lane per iteration
        constexpr int HV = (BM * BK) / 8;
#pragma unroll
        for (int i = part * 32 + lane; i < HV; i += WPT * 32) {
            const int r = i / (BK / 8), kk = (i % (BK / 8)) * 8;
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            const uint4 v = (r < nrow) ? *reinterpret_cast<const uint4*>(
                                             x + static_cast<std::size_t>(row0 + r) * k + (k0 + kk))
                                       : z;
            *reinterpret_cast<uint4*>(&sx[r][kk]) = v;
        }
        __syncthreads();

#pragma unroll
        for (int kw = 0; kw < KWC; ++kw) {
            const int w = (k0 >> 3) + kw;
            const int4 q = *reinterpret_cast<const int4*>(wp + w * 4);   // 4 words = 32 weights, one scale group
            const float s = __half2float(sps[w >> 4]);
            const unsigned int a_lo = nibs_lo((unsigned int)q.x);
            const unsigned int b_lo = nibs_lo((unsigned int)q.y);
            const unsigned int c_lo = nibs_lo((unsigned int)q.z);
            const unsigned int d_lo = nibs_lo((unsigned int)q.w);
            const unsigned int a_hi = nibs_hi((unsigned int)q.x);
            const unsigned int b_hi = nibs_hi((unsigned int)q.y);
            const unsigned int c_hi = nibs_hi((unsigned int)q.z);
            const unsigned int d_hi = nibs_hi((unsigned int)q.w);
            const int kk = kw * 8;
#pragma unroll
            for (int r = 0; r < BM; ++r) {
                if (r >= nrow) continue;
                const int base = r * HPR + (kk >> 1);
                const unsigned int a0 = sp32[base + 0];
                const unsigned int a1 = sp32[base + 1];
                const unsigned int a2 = sp32[base + 2];
                const unsigned int a3 = sp32[base + 3];
                // 4 columns (rows 0..3) or 2 columns twice as long (rows 4..7, second half of the window)
                if (BM == 4) {
                    const int p0 = __dp4a(a0, (int)(a_lo | (b_lo << 8)), __dp4a(a1, (int)(c_lo | (d_lo << 8)), 0));
                    const int p1 = __dp4a(a0, (int)(a_hi | (b_hi << 8)), __dp4a(a1, (int)(c_hi | (d_hi << 8)), 0));
                    acc[r].x = fmaf((float)p0, s, acc[r].x);
                    acc[r].y = fmaf((float)p1, s, acc[r].y);
                } else {
                    const int p0 = __dp4a(a0, (int)(a_lo | (b_lo << 8)), __dp4a(a1, (int)(c_lo | (d_lo << 8)),
                                     __dp4a(a2, (int)(a_hi | (b_hi << 8)), __dp4a(a3, (int)(c_hi | (d_hi << 8)), 0))));
                    acc[r].x = fmaf((float)p0, s, acc[r].x);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r >= nrow) continue;
        __half2* out = reinterpret_cast<__half2*>(y + static_cast<std::size_t>(row0 + r) * n + col);
        out[0] = __floats2half2_rn(acc[r].x, acc[r].y);
        out[1] = __floats2half2_rn(acc[r].z, acc[r].w);
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    const int gy1 = (m + 3) / 4;
    const int gy2 = (m + 5) / 4;
    if (n % 256 != 0 || (m <= 8 && gy1 <= gy2)) {
        // 4 rows per block, 256 columns: weights are read once per 4 rows
        w4a16_gemm_kernel<4, 256, 128, 8><<<dim3(n / 256, gy1), THREADS, 0, stream>>>(x, packed_w, packed_s, y, m, n, k);
    } else {
        // 8 rows per block, 512 columns: weights are read once per 8 rows (rows >= m are masked)
        w4a16_gemm_kernel<8, 512, 128, 16><<<dim3(n / 512, gy2), THREADS, 0, stream>>>(x, packed_w, packed_s, y, m, n, k);
    }
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    cudaMemcpyAsync(packed_w, qweight, static_cast<std::size_t>(n) * (k / 8) * sizeof(unsigned int),
                    cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(packed_s, scales, static_cast<std::size_t>(n) * (k / W4_GROUP) * sizeof(__half),
                    cudaMemcpyDeviceToDevice, stream);
}
