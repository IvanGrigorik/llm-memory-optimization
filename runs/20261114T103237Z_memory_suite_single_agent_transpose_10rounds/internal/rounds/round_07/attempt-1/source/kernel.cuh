// Tiled float32 transpose, 128x64 tile with 512 threads.
// - shared staging: transposed 16-B chunks, XOR swizzle, no padding, 32768 B
//   -> 3 blocks/SM x 16 warps = 48 warps = 100% occupancy (was 5x8 = 83%).
// - drain: all 32 lanes of a warp write one output row -> 512 B contiguous per
//   store instruction (was 2 rows x 256 B).
// - fill: 4 coalesced float4 loads + 4x4 register transpose -> 4 chunk stores.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

namespace {
constexpr int TROWS = 128;   // tile rows (input rows)
constexpr int TCOLS = 64;    // tile cols (input cols)
constexpr int CHUNKS = TCOLS * (TROWS / 4);   // 2048 chunks of 16 B
}

__global__ __launch_bounds__(512, 3)
void transpose_kernel(const float* __restrict__ input, float* __restrict__ output,
                      int rows, int cols) {
    __shared__ float4 st[CHUNKS];

    const int tid  = threadIdx.x;
    const int row0 = blockIdx.y * TROWS;
    const int col0 = blockIdx.x * TCOLS;

    // ---- fill ----
    const int br = tid >> 4;          // sub-block row 0..31
    const int bc = tid & 15;          // sub-block col 0..15
    const int r0 = row0 + (br << 2);
    const int c0 = col0 + (bc << 2);
    if (r0 < rows && c0 < cols) {
        const size_t base = (size_t)r0 * cols + c0;
        const float4 v0 = *(const float4*)(input + base);
        const float4 v1 = *(const float4*)(input + base + cols);
        const float4 v2 = *(const float4*)(input + base + 2 * cols);
        const float4 v3 = *(const float4*)(input + base + 3 * cols);
        const int swz = br ^ (bc & 7);
        const int cl  = bc << 2;
        st[(cl + 0) * 32 + swz] = make_float4(v0.x, v1.x, v2.x, v3.x);
        st[(cl + 1) * 32 + swz] = make_float4(v0.y, v1.y, v2.y, v3.y);
        st[(cl + 2) * 32 + swz] = make_float4(v0.z, v1.z, v2.z, v3.z);
        st[(cl + 3) * 32 + swz] = make_float4(v0.w, v1.w, v2.w, v3.w);
    }
    __syncthreads();

    // ---- drain: one output row per warp, 512 B contiguous per instruction ----
    const int h  = tid & 31;   // chunk = input rows 4h..4h+3
    const int cb = tid >> 5;   // 0..15
    const int gr = row0 + (h << 2);
    if (gr < rows) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int c = cb + (i << 4);
            if (col0 + c < cols) {
                const float4 v = st[c * 32 + (h ^ ((c >> 2) & 7))];
                *(float4*)(output + (size_t)(col0 + c) * rows + gr) = v;
            }
        }
    }
}

// Generic path for shapes whose rows/cols are not multiples of 4 (alignment).
__global__ void transpose_kernel_generic(const float* __restrict__ input, float* __restrict__ output,
                                         int rows, int cols) {
    __shared__ float tile[32][33];
    const int c = blockIdx.x * 32 + threadIdx.x;  // input column
    const int r = blockIdx.y * 32 + threadIdx.y;  // input row
    if (r < rows && c < cols)
        tile[threadIdx.y][threadIdx.x] = input[(size_t)r * cols + c];
    __syncthreads();
    const int orow = blockIdx.y * 32 + threadIdx.x;  // output column = input row
    const int ocol = blockIdx.x * 32 + threadIdx.y;  // output row    = input column
    if (orow < rows && ocol < cols)
        output[(size_t)ocol * rows + orow] = tile[threadIdx.x][threadIdx.y];
}

inline void launch_transpose(const float* input, float* output, int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    if ((rows & 3) == 0 && (cols & 3) == 0) {
        const dim3 block(512);
        const dim3 grid((cols + TCOLS - 1) / TCOLS, (rows + TROWS - 1) / TROWS);
        transpose_kernel<<<grid, block, 0, stream>>>(input, output, rows, cols);
    } else {
        const dim3 block(32, 32);
        const dim3 grid((cols + 31) / 32, (rows + 31) / 32);
        transpose_kernel_generic<<<grid, block, 0, stream>>>(input, output, rows, cols);
    }
}
