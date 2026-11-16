// W4A16 GEMV: one warp owns 8 output columns and its 32 lanes split k, so the
// weight reads are 16 B vector loads walking contiguous uint4 words of a column.
// Changes vs round 1: the 4-bit dequant is decoded once per (column, word) and
// reused by all 4 x rows (round 1 redid the decode per row => 4x the ALU work),
// rows are clamped instead of branch-skipped so the hot loop is branch free, and
// the block is 4 warps (128 threads) to keep register pressure at 3 blocks/SM.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;   // weights per scale along k
constexpr int W4_CW = 8;        // output columns per warp
constexpr int W4_WARPS = 4;     // warps per block
constexpr int W4_BLOCK = W4_WARPS * 32;
constexpr int W4_COLS = W4_WARPS * W4_CW;   // columns per block

// (nibble - 8) as float, no int->float conversion; exact for nibble in 0..15.
__device__ __forceinline__ float w4_nibf(unsigned int p, int q) {
    return __uint_as_float(0x4B000000u | ((p >> (4 * q)) & 15u)) - 8388616.0f;
}

__global__ void __launch_bounds__(W4_BLOCK)
w4a16_gemv_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ qweight,
                  const __half* __restrict__ scales, float* __restrict__ y, int m, int n, int k) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int col0 = blockIdx.x * W4_COLS + warp * W4_CW;
    if (col0 >= n) return;                    // warp-uniform exit

    const int words = k >> 3;                 // uint32 words per column
    const int groups = words >> 2;            // uint4 groups per column (32 nibbles)
    const int sgroups = k / W4_GROUP;         // scales per column

    const uint4* __restrict__ wq = reinterpret_cast<const uint4*>(qweight) + (std::size_t)col0 * groups;
    const __half* __restrict__ sb = scales + (std::size_t)col0 * sgroups;

    // Out-of-range columns are clamped to the last valid column: loads stay in
    // bounds and only the store is masked, so the inner loop has no column branch.
    int coff[W4_CW], soff[W4_CW];
    #pragma unroll
    for (int c = 0; c < W4_CW; ++c) {
        const int d = (c < n - col0) ? c : (n - 1 - col0);
        coff[c] = d * groups;
        soff[c] = d * sgroups;
    }

    const uint4* __restrict__ xq = reinterpret_cast<const uint4*>(x);
    const int xstride = k >> 3;               // uint4 per x row

    for (int r0 = 0; r0 < m; r0 += 4) {
        const int nr = (m - r0) < 4 ? (m - r0) : 4;
        int xoff[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) xoff[r] = ((r < nr) ? (r0 + r) : (m - 1)) * xstride;

        float acc[4][W4_CW];
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int c = 0; c < W4_CW; ++c) acc[r][c] = 0.0f;

        #pragma unroll 1
        for (int g = lane; g < groups; g += 32) {
            uint4 wv[W4_CW];
            float sc[W4_CW];
            #pragma unroll
            for (int c = 0; c < W4_CW; ++c) {
                wv[c] = __ldcs(wq + coff[c] + g);            // streaming, 16 B coalesced
                sc[c] = __half2float(__ldg(sb + soff[c] + (g >> 2)));
            }
            const uint4* xp = xq + 4 * g;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float xf[4][8];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint4 xv = __ldg(xp + xoff[r] + j);
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
                    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
                    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
                    xf[r][0] = f0.x; xf[r][1] = f0.y;
                    xf[r][2] = f1.x; xf[r][3] = f1.y;
                    xf[r][4] = f2.x; xf[r][5] = f2.y;
                    xf[r][6] = f3.x; xf[r][7] = f3.y;
                }
                #pragma unroll
                for (int c = 0; c < W4_CW; ++c) {
                    const unsigned int p = (j == 0) ? wv[c].x : (j == 1) ? wv[c].y
                                        : (j == 2) ? wv[c].z : wv[c].w;
                    const float s = sc[c];
                    const float w0 = w4_nibf(p, 0) * s, w1 = w4_nibf(p, 1) * s;
                    const float w2 = w4_nibf(p, 2) * s, w3 = w4_nibf(p, 3) * s;
                    const float w4 = w4_nibf(p, 4) * s, w5 = w4_nibf(p, 5) * s;
                    const float w6 = w4_nibf(p, 6) * s, w7 = w4_nibf(p, 7) * s;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {          // one decode, four rows
                        float t = acc[r][c];
                        t = fmaf(w0, xf[r][0], t);
                        t = fmaf(w1, xf[r][1], t);
                        t = fmaf(w2, xf[r][2], t);
                        t = fmaf(w3, xf[r][3], t);
                        t = fmaf(w4, xf[r][4], t);
                        t = fmaf(w5, xf[r][5], t);
                        t = fmaf(w6, xf[r][6], t);
                        t = fmaf(w7, xf[r][7], t);
                        acc[r][c] = t;
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r >= nr) break;
            #pragma unroll
            for (int c = 0; c < W4_CW; ++c) {
                float s = acc[r][c];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
                if (lane == 0 && col0 + c < n)
                    y[(std::size_t)(r0 + r) * n + col0 + c] = s;
            }
        }
    }
}

inline void launch_w4a16_gemv(const __half* x, const unsigned int* qweight, const __half* scales, float* y, int m,
                              int n, int k, cudaStream_t stream) {
    const int grid = (n + W4_COLS - 1) / W4_COLS;
    w4a16_gemv_kernel<<<grid, W4_BLOCK, 0, stream>>>(x, qweight, scales, y, m, n, k);
}
