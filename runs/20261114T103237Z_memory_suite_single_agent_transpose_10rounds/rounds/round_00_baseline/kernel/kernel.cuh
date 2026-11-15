// Baseline float32 matrix transpose. Only this file is editable.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

// One thread per element. A warp reads 32 consecutive floats of one input row
// (coalesced) and writes them to 32 different output rows (strided by rows*4 bytes).
__global__ void transpose_kernel(const float* __restrict__ input, float* __restrict__ output,
                                 int rows, int cols) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r < rows && c < cols)
        output[static_cast<std::size_t>(c) * rows + r] = input[static_cast<std::size_t>(r) * cols + c];
}

inline void launch_transpose(const float* input, float* output, int rows, int cols, cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid((cols + 31) / 32, (rows + 7) / 8);
    transpose_kernel<<<grid, block, 0, stream>>>(input, output, rows, cols);
}
