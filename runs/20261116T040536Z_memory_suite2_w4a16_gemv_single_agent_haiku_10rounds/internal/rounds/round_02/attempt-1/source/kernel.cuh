// W4A16 GEMV: warp-per-group-of-columns, lane-interleaved weight words (coalesced),
// x loaded as 16-B vectors and reused across 8 columns per warp. Register cap for more warps/SM.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k
constexpr int W4_COLS = 8;     // output columns per warp
constexpr int W4_WARPS = 4;    // warps per block
constexpr int W4_ROWS = 4;     // x rows handled per launch
constexpr int W4_MINBLK = 6;   // resident blocks per SM target (caps registers at ~85)

// Lane l reads word (32*q + l) of each column: a warp reads 128 contiguous bytes per load.
// x for the same 8 k-values is loaded once per step (16 B per lane) and reused for all columns.
__global__ void __launch_bounds__(W4_WARPS * 32, W4_MINBLK)
w4a16_gemv_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ qweight,
                  const __half* __restrict__ scales, float* __restrict__ y, int n, int k, int mr) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int col0 = (blockIdx.x * W4_WARPS + warp) * W4_COLS;
    if (col0 >= n) return;  // warp-uniform
    const int W = k >> 3;        // words per column
    const int G = k / W4_GROUP;  // scales per column
    const int NQ = (W + 31) >> 5;

    float acc[W4_COLS][W4_ROWS];
#pragma unroll
    for (int c = 0; c < W4_COLS; ++c)
#pragma unroll
        for (int r = 0; r < W4_ROWS; ++r) acc[c][r] = 0.f;

#pragma unroll 2
    for (int q = 0; q < NQ; ++q) {
        const int word = (q << 5) + lane;
        const bool valid = word < W;
        const int wc = valid ? word : 0;

        // x: 8 k-values per row per lane, as float
        float xf[W4_ROWS][8];
#pragma unroll
        for (int r = 0; r < W4_ROWS; ++r) {
            unsigned int u[4] = {0u, 0u, 0u, 0u};
            if (valid && r < mr) {
                const uint4 v = *reinterpret_cast<const uint4*>(x + (size_t)r * k + (size_t)wc * 8);
                u[0] = v.x; u[1] = v.y; u[2] = v.z; u[3] = v.w;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&u[i]));
                xf[r][2 * i] = f.x;
                xf[r][2 * i + 1] = f.y;
            }
        }

        // weight words and group scales for each column
        unsigned int wv[W4_COLS];
        float sc[W4_COLS];
#pragma unroll
        for (int c = 0; c < W4_COLS; ++c) {
            const int col = min(col0 + c, n - 1);
            wv[c] = valid ? __ldcs(qweight + (size_t)col * W + wc) : 0u;
            sc[c] = __half2float(scales[(size_t)col * G + (wc >> 4)]);
        }

#pragma unroll
        for (int c = 0; c < W4_COLS; ++c) {
            float wf[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) wf[j] = (float)((int)((wv[c] >> (4 * j)) & 15u) - 8);
#pragma unroll
            for (int r = 0; r < W4_ROWS; ++r) {
                float p = 0.f;
#pragma unroll
                for (int j = 0; j < 8; ++j) p = fmaf(xf[r][j], wf[j], p);
                acc[c][r] = fmaf(p, sc[c], acc[c][r]);
            }
        }
    }

    // warp reduce each (col,row) accumulator; lane c*4+r writes its own value
#pragma unroll
    for (int c = 0; c < W4_COLS; ++c)
#pragma unroll
        for (int r = 0; r < W4_ROWS; ++r) {
            float v = acc[c][r];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == c * W4_ROWS + r && r < mr && col0 + c < n)
                y[(size_t)r * n + col0 + c] = v;
        }
}

inline void launch_w4a16_gemv(const __half* x, const unsigned int* qweight, const __half* scales, float* y, int m,
                              int n, int k, cudaStream_t stream) {
    const int cols_per_block = W4_WARPS * W4_COLS;
    const dim3 grid((n + cols_per_block - 1) / cols_per_block);
    for (int r0 = 0; r0 < m; r0 += W4_ROWS) {
        const int mr = (m - r0 < W4_ROWS) ? (m - r0) : W4_ROWS;
        w4a16_gemv_kernel<<<grid, W4_WARPS * 32, 0, stream>>>(
            x + (size_t)r0 * k, qweight, scales, y + (size_t)r0 * n, n, k, mr);
    }
}
