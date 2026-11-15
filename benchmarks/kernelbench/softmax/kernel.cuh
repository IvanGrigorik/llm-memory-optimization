// Straightforward CUDA starting implementation for KernelBench level 1 task 23.
// Only this file may be edited by the optimization agents.
#pragma once
#include <cuda_runtime.h>
#include <cmath>

// One 256-thread block per row; three streaming passes over each input row.
__global__ void softmax_kernel(const float* input, float* output, int rows, int cols) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int lane = threadIdx.x;
    const size_t base = size_t(row) * cols;
    __shared__ float scratch[256];
    float maximum = -INFINITY;
    for (int col = lane; col < cols; col += blockDim.x)
        maximum = fmaxf(maximum, input[base + col]);
    scratch[lane] = maximum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride; stride >>= 1) {
        if (lane < stride) scratch[lane] = fmaxf(scratch[lane], scratch[lane + stride]);
        __syncthreads();
    }
    maximum = scratch[0];
    // Every lane must capture the maximum before the shared reduction is reused.
    __syncthreads();
    float denominator = 0.0f;
    for (int col = lane; col < cols; col += blockDim.x)
        denominator += expf(input[base + col] - maximum);
    scratch[lane] = denominator;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride; stride >>= 1) {
        if (lane < stride) scratch[lane] += scratch[lane + stride];
        __syncthreads();
    }
    denominator = scratch[0];
    for (int col = lane; col < cols; col += blockDim.x)
        output[base + col] = expf(input[base + col] - maximum) / denominator;
}

inline void launch_softmax(const float* input, float* output, int rows, int cols,
                           cudaStream_t stream) {
    softmax_kernel<<<rows, 256, 0, stream>>>(input, output, rows, cols);
}
