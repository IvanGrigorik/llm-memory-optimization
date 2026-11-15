// Tiled float32 transpose with a 128-row x 64-col tile (32 KiB shared).
// Block is 32x16 = 512 threads; each thread owns one 4x4 sub-tile: 4 coalesced
// float4 global loads, a 4x4 register transpose, 4 float4 shared stores. The
// store phase is the mirror image: 4 float4 shared loads and 4 float4 global
// stores, so every warp store covers 512 contiguous bytes of one output row.
// Shared tile is unpadded; the 4-row groups are rotated by c/4 so both the
// transposed store and the transposed load stay bank-conflict free.
// 32 KiB/block with 512 threads gives 3 blocks/SM = 100% occupancy.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

namespace {
constexpr int TR    = 128;            // tile rows
constexpr int TC    = 64;             // tile cols
constexpr int BX    = 32;             // blockDim.x
constexpr int BY    = 16;             // blockDim.y
constexpr int NSH   = TR * TC;        // 8192 floats = 32 KiB
constexpr int TOT   = TR * TC;        // elements per tile
constexpr int NTH   = BX * BY;        // 512 threads

// shared index for (column c in [0,TC), row r in [0,TR)); 4 consecutive rows of
// one column stay contiguous and 16B aligned.
__device__ __forceinline__ int swz(int c, int r) {
    return c * TR + ((((r >> 2) + (c >> 2)) & 31) << 2) + (r & 3);
}
}

__global__ void __launch_bounds__(NTH, 3)
transpose_kernel(const float* __restrict__ input, float* __restrict__ output,
                 int rows, int cols) {
    __shared__ __align__(16) float sh[NSH];

    const int r0 = blockIdx.y * TR;
    const int c0 = blockIdx.x * TC;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    // ---------------- load: global row-major -> shared transposed -------------
    if ((cols & 3) == 0 && c0 + TC <= cols) {
        const int cg = tx & 15;              // column group  0..15
        const int rg = 2 * ty + (tx >> 4);   // row group     0..31
        const int cb = c0 + 4 * cg;
        const int rb = r0 + 4 * rg;
        float m[4][4];
#pragma unroll
        for (int a = 0; a < 4; ++a) {
            const int r = rb + a;
            float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
            if (r < rows)
                t = *reinterpret_cast<const float4*>(input + (std::size_t)r * cols + cb);
            m[a][0] = t.x; m[a][1] = t.y; m[a][2] = t.z; m[a][3] = t.w;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 w = make_float4(m[0][j], m[1][j], m[2][j], m[3][j]);
            *reinterpret_cast<float4*>(&sh[swz(4 * cg + j, 4 * rg)]) = w;
        }
    } else {
#pragma unroll
        for (int k = 0; k < TOT / NTH; ++k) {
            const int idx = ty * BX + tx + k * NTH;
            const int rr  = idx / TC;
            const int cc  = idx % TC;
            const int r = r0 + rr, c = c0 + cc;
            sh[swz(cc, rr)] = (r < rows && c < cols)
                            ? input[(std::size_t)r * cols + c] : 0.f;
        }
    }
    __syncthreads();

    // ---------------- store: shared transposed -> global row-major ------------
    if ((rows & 3) == 0 && r0 + TR <= rows) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = c0 + 4 * ty + j;
            if (c < cols) {
                const float4 w = *reinterpret_cast<const float4*>(&sh[swz(4 * ty + j, 4 * tx)]);
                *reinterpret_cast<float4*>(output + (std::size_t)c * rows + (r0 + 4 * tx)) = w;
            }
        }
    } else {
#pragma unroll
        for (int k = 0; k < TOT / NTH; ++k) {
            const int idx = ty * BX + tx + k * NTH;
            const int cc  = idx / TR;
            const int rr  = idx % TR;
            const int r = r0 + rr, c = c0 + cc;
            if (r < rows && c < cols) output[(std::size_t)c * rows + r] = sh[swz(cc, rr)];
        }
    }
}

inline void launch_transpose(const float* input, float* output, int rows, int cols,
                             cudaStream_t stream) {
    const dim3 block(BX, BY);
    const dim3 grid((cols + TC - 1) / TC, (rows + TR - 1) / TR);
    transpose_kernel<<<grid, block, 0, stream>>>(input, output, rows, cols);
}
