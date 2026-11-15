// Register-blocked float32 transpose: no shared memory, no barrier.
// Each thread owns a 4x4 sub-block: 4 coalesced float4 loads (one per row),
// a 4x4 transpose in registers, 4 coalesced float4 stores (one per column).
// Per warp a store instruction writes 16 rows x 32 B, each sector fully used.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

namespace {
constexpr int TILE = 64;   // 64x64 elements per block = 16x16 sub-blocks of 4x4
constexpr int TILE_THREADS = 256;
}

// Fast path: requires rows % 4 == 0 and cols % 4 == 0 (float4 alignment).
__global__ __launch_bounds__(256, 6)
void transpose_kernel(const float* __restrict__ input, float* __restrict__ output,
                      int rows, int cols) {
    const int br = threadIdx.x >> 4;        // sub-block row    0..15
    const int bc = threadIdx.x & 15;        // sub-block column 0..15
    const int r0 = blockIdx.y * TILE + (br << 2);  // first input row
    const int c0 = blockIdx.x * TILE + (bc << 2);  // first input column

    if (r0 < rows && c0 < cols) {
        const std::size_t in_base = static_cast<std::size_t>(r0) * cols + c0;
        float4 v0, v1, v2, v3;
        v0 = __ldg(reinterpret_cast<const float4*>(input + in_base));
        v1 = __ldg(reinterpret_cast<const float4*>(input + in_base + cols));
        v2 = __ldg(reinterpret_cast<const float4*>(input + in_base + 2 * cols));
        v3 = __ldg(reinterpret_cast<const float4*>(input + in_base + 3 * cols));

        // 4x4 transpose in registers; out[j] = column c0+j over rows r0..r0+3
        float* obase = output + static_cast<std::size_t>(c0) * rows + r0;
        *reinterpret_cast<float4*>(obase)             = make_float4(v0.x, v1.x, v2.x, v3.x);
        *reinterpret_cast<float4*>(obase + rows)      = make_float4(v0.y, v1.y, v2.y, v3.y);
        *reinterpret_cast<float4*>(obase + 2 * rows)  = make_float4(v0.z, v1.z, v2.z, v3.z);
        *reinterpret_cast<float4*>(obase + 3 * rows)  = make_float4(v0.w, v1.w, v2.w, v3.w);
    }
}

// Generic path for shapes whose rows/cols are not multiples of 4 (alignment).
__global__ void transpose_kernel_generic(const float* __restrict__ input, float* __restrict__ output,
                                         int rows, int cols) {
    __shared__ float tile[32][33];
    const int c = blockIdx.x * 32 + threadIdx.x;  // input column
    const int r = blockIdx.y * 32 + threadIdx.y;  // input row
    if (r < rows && c < cols)
        tile[threadIdx.y][threadIdx.x] = input[static_cast<std::size_t>(r) * cols + c];
    __syncthreads();
    const int orow = blockIdx.y * 32 + threadIdx.x;  // output column = input row
    const int ocol = blockIdx.x * 32 + threadIdx.y;  // output row    = input column
    if (orow < rows && ocol < cols)
        output[static_cast<std::size_t>(ocol) * rows + orow] = tile[threadIdx.x][threadIdx.y];
}

inline void launch_transpose(const float* input, float* output, int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return;
    if ((rows & 3) == 0 && (cols & 3) == 0) {
        const dim3 block(TILE_THREADS);
        const dim3 grid((cols + TILE - 1) / TILE, (rows + TILE - 1) / TILE);
        transpose_kernel<<<grid, block, 0, stream>>>(input, output, rows, cols);
    } else {
        const dim3 block(32, 32);
        const dim3 grid((cols + 31) / 32, (rows + 31) / 32);
        transpose_kernel_generic<<<grid, block, 0, stream>>>(input, output, rows, cols);
    }
}
