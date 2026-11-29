
// W4A16 GEMM (4-bit weights, FP16 x, FP16 y, one FP16 scale per 128 k). Only this file is editable.
// Round 4 (built on round 0), strategies: Uncoalesced access, Missing reuse, Unvectorized loads.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k
constexpr int THREADS = 256;

// nibbles 0..3 of w -> bytes 0..3 (low nibble first)
__device__ __forceinline__ unsigned int nibs_lo(unsigned int w) {
    return __byte_perm(w, w, 0x6420) & 0x00ff00ffu;
}
// nibbles 4..7 of w -> bytes 0..3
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
    const int row0 = blockIdx.y * BM;
    const int nrow = min(BM, m - row0);         // masked rows never touch x or y
    const int kwords = k >> 3;

    const unsigned int* wp = W + static_cast<std::size_t>(cb) * kwords;
    const __half* sps = S + static_cast<std::size_t>(cb) * (k / W4_GROUP);

    float4 acc[4];                              // lane columns 0,1,4,5 x 4 rows of y in FP32
#pragma unroll
    for (int r = 0; r < 4; ++r) acc[r] = make_float4(0.f, 0.f, 0.f, 0.f);
    // two 4-column groups per warp: lanes 0..15 -> columns cb+0..15, lanes 16..31 -> cb+16..31
    const int cb = blockIdx.x * BN + gi * 32 + (lane & 15) * 2;   // even, so every 8 B half2 store is aligned
    const int sgn = (lane < 16) ? 1.f : -1.f;                    // folds the swapped column order of lanes 16..31

    for (int k0 = 0; k0 < k; k0 += BK) {
        // stage BM x BK halves of x with 16 B loads/stores; reused by every column of the block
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
            // one 16 B window: 4 k-words of this column, 32 weights, exactly one 128-weight scale group
            const int4 q = *reinterpret_cast<const int4*>(wp + w * 4);
            const float s = __half2float(sps[w >> 4]) * sgn;   // sign selects this lane's column order
            const unsigned int qx = (unsigned int)q.x, qy = (unsigned int)q.y;
            const unsigned int qz = (unsigned int)q.z, qw = (unsigned int)q.w;
            // weights for rows 0..3 (k-words 0,1 -> x halves 0..3) and rows 4..7 (k-words 2,3 -> halves 4..7)
            const unsigned int lo01 = nibs_lo(qx) | (nibs_lo(qy) << 8);
            const unsigned int hi01 = nibs_hi(qx) | (nibs_hi(qy) << 8);
            const int kk = kw * 8;
#pragma unroll
            for (int r = 0; r < BM; ++r) {
                if (r >= nrow) continue;
                const int base = r * HPR + (kk >> 1);
                const int a0 = (int)sp32[base + 0];
                const int a1 = (int)sp32[base + 1];
                if (BM == 4) {
                    // 4 columns per lane: low nibbles (weights 0..3) and high nibbles (weights 4..7), k-words 0,1
                    const int n0 = (int)((lo01 & 0x0000ffffu) | ((hi01 & 0x0000ffffu) << 16));
                    const int n1 = (int)(((lo01 >> 16) & 0x0000ffffu) | ((hi01 >> 16) << 16));
                    const int p = __dp4a(a0, n0, __dp4a(a1, n1, 0));
                    acc[r].x = fmaf((float)p, s, acc[r].x);
                } else {
                    const unsigned int lo23 = nibs_lo(qz) | (nibs_lo(qw) << 8);
                    const unsigned int hi23 = nibs_hi(qz) | (nibs_hi(qw) << 8);
                    const int a2 = (int)sp32[base + 2];
                    const int a3 = (int)sp32[base + 3];
                    const int n0 = (int)((lo01 & 0x0000ffffu) | ((hi01 & 0x0000ffffu) << 16));
                    const int n1 = (int)(((lo01 >> 16) & 0x0000ffffu) | ((hi01 >> 16) << 16));
                    const int n2 = (int)((lo23 & 0x0000ffffu) | ((hi23 & 0x0000ffffu) << 16));
                    const int n3 = (int)(((lo23 >> 16) & 0x0000ffffu) | ((hi23 >> 16) << 16));
                    const int p = __dp4a(a0, n0, __dp4a(a1, n1, __dp4a(a2, n2, __dp4a(a3, n3, 0))));
                    acc[r].x = fmaf((float)p, s, acc[r].x);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r >= nrow) continue;
        // four 8 B half2 stores: columns cb, cb+1 then cb+4, cb+5 (cb is even -> always aligned)
        const float4 v = acc[r];
        __half2* out = reinterpret_cast<__half2*>(y + static_cast<std::size_t>(row0 + r) * n + cb);
        out[0] = __floats2half2_rn(v.x, v.y);
        out[2] = __floats2half2_rn(v.z, v.w);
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
