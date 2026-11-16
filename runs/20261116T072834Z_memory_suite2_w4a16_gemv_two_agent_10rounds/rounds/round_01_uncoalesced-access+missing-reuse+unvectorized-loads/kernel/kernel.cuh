// W4A16 GEMV: each warp owns CW output columns, its 32 lanes split k; x stays in
// registers and is reused across the CW columns; weights streamed with ld.global.cs.
// Strategies: coalesced k-major access (lanes walk contiguous words of one column),
// weight reuse over all m rows of x (one pass over the 448 MiB), 16 B vector loads.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;   // weights per scale along k
constexpr int W4_CW = 8;        // output columns per warp
constexpr int W4_RW = 4;        // rows handled per pass over the weights
constexpr int W4_WARPS = 8;     // warps per block
constexpr int W4_BLOCK = W4_WARPS * 32;
constexpr int W4_COLS = W4_WARPS * W4_CW;   // columns per block

__device__ __forceinline__ float w4_nib(unsigned int p, int j) {
    // (nibble - 8) as float without an integer-to-float conversion.
    return __uint_as_float(0x4B000000u | ((p >> (4 * j)) & 15u)) - 8388616.0f;
}

__global__ void __launch_bounds__(W4_BLOCK)
w4a16_gemv_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ qweight,
                  const __half* __restrict__ scales, float* __restrict__ y, int m, int n, int k) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int col0 = blockIdx.x * W4_COLS + warp * W4_CW;
    if (col0 >= n) return;
    const int words = k >> 3;          // uint32 words per column
    const int groups = words >> 2;     // uint4 groups per column (32 nibbles each)
    const int sgroups = k / W4_GROUP;  // scales per column

    const unsigned int* wp[W4_CW];
    const __half* sp[W4_CW];
    bool ok[W4_CW];
    #pragma unroll
    for (int c = 0; c < W4_CW; ++c) {
        const int col = col0 + c;
        ok[c] = col < n;
        const int cc = ok[c] ? col : (n - 1);
        wp[c] = qweight + (std::size_t)cc * words;
        sp[c] = scales + (std::size_t)cc * sgroups;
    }

    const int rlimit = m < W4_RW ? m : W4_RW;
    for (int r0 = 0; r0 < m; r0 += W4_RW) {
        const int nr = (m - r0) < rlimit ? (m - r0) : rlimit;
        float acc[W4_RW][W4_CW];
        #pragma unroll
        for (int r = 0; r < W4_RW; ++r)
            #pragma unroll
            for (int c = 0; c < W4_CW; ++c) acc[r][c] = 0.0f;

        for (int g = lane; g < groups; g += 32) {
            const int sg = g >> 2;
            uint4 wv[W4_CW];
            float sc[W4_CW];
            #pragma unroll
            for (int c = 0; c < W4_CW; ++c) {
                wv[c] = __ldcs(reinterpret_cast<const uint4*>(wp[c]) + g);
                sc[c] = __half2float(__ldg(sp[c] + sg));
            }
            const uint4* xb = reinterpret_cast<const uint4*>(x) + ((std::size_t)(r0 * k) >> 3) + 4 * (std::size_t)g;
            #pragma unroll
            for (int r = 0; r < W4_RW; ++r) {
                if (r >= nr) break;
                const uint4* xp = xb + (std::size_t)r * (k >> 3);
                uint4 x0 = __ldg(xp + 0), x1 = __ldg(xp + 1), x2 = __ldg(xp + 2), x3 = __ldg(xp + 3);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint4 xv = (j == 0) ? x0 : (j == 1) ? x1 : (j == 2) ? x2 : x3;
                    const __half2 h0 = *reinterpret_cast<const __half2*>(&xv.x);
                    const __half2 h1 = *reinterpret_cast<const __half2*>(&xv.y);
                    const __half2 h2 = *reinterpret_cast<const __half2*>(&xv.z);
                    const __half2 h3 = *reinterpret_cast<const __half2*>(&xv.w);
                    const float2 f0 = __half22float2(h0);
                    const float2 f1 = __half22float2(h1);
                    const float2 f2 = __half22float2(h2);
                    const float2 f3 = __half22float2(h3);
                    #pragma unroll
                    for (int c = 0; c < W4_CW; ++c) {
                        if (!ok[c]) continue;
                        const unsigned int p = (j == 0) ? wv[c].x : (j == 1) ? wv[c].y : (j == 2) ? wv[c].z : wv[c].w;
                        const float s = sc[c];
                        float t = acc[r][c];
                        t = fmaf(w4_nib(p, 0) * s, f0.x, t);
                        t = fmaf(w4_nib(p, 1) * s, f0.y, t);
                        t = fmaf(w4_nib(p, 2) * s, f1.x, t);
                        t = fmaf(w4_nib(p, 3) * s, f1.y, t);
                        t = fmaf(w4_nib(p, 4) * s, f2.x, t);
                        t = fmaf(w4_nib(p, 5) * s, f2.y, t);
                        t = fmaf(w4_nib(p, 6) * s, f3.x, t);
                        t = fmaf(w4_nib(p, 7) * s, f3.y, t);
                        acc[r][c] = t;
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < W4_RW; ++r) {
            if (r >= nr) break;
            #pragma unroll
            for (int c = 0; c < W4_CW; ++c) {
                if (!ok[c]) continue;
                float s = acc[r][c];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
                if (lane == 0)
                    y[(std::size_t)(r0 + r) * n + (col0 + c)] = s;
            }
        }
    }
}

inline void launch_w4a16_gemv(const __half* x, const unsigned int* qweight, const __half* scales, float* y, int m,
                              int n, int k, cudaStream_t stream) {
    const int grid = (n + W4_COLS - 1) / W4_COLS;
    w4a16_gemv_kernel<<<grid, W4_BLOCK, 0, stream>>>(x, qweight, scales, y, m, n, k);
}
