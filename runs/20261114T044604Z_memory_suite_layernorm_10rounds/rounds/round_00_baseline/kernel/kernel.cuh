// Straightforward CUDA starting implementation for KernelBench level 1 task 40.
// Only this file may be edited by the optimization agents.
#pragma once
#include <cuda_runtime.h>
#include <cmath>

// One 256-thread block per row: a mean pass, a variance pass and a write pass,
// each streaming the whole row from global memory.
__global__ void layernorm_kernel(const float* input, const float* weight, const float* bias,
                                 float* output, int rows, long long cols, float eps) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int lane = threadIdx.x;
    const size_t base = size_t(row) * size_t(cols);
    __shared__ float scratch[256];

    float sum = 0.0f;
    for (long long col = lane; col < cols; col += blockDim.x)
        sum += input[base + col];
    scratch[lane] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride; stride >>= 1) {
        if (lane < stride) scratch[lane] += scratch[lane + stride];
        __syncthreads();
    }
    const float mean = scratch[0] / float(cols);
    // Every lane must read the mean before the shared buffer is reused.
    __syncthreads();

    float squares = 0.0f;
    for (long long col = lane; col < cols; col += blockDim.x) {
        const float centered = input[base + col] - mean;
        squares += centered * centered;
    }
    scratch[lane] = squares;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride; stride >>= 1) {
        if (lane < stride) scratch[lane] += scratch[lane + stride];
        __syncthreads();
    }
    // Biased variance, as in torch.nn.LayerNorm.
    const float inverse_std = 1.0f / sqrtf(scratch[0] / float(cols) + eps);

    for (long long col = lane; col < cols; col += blockDim.x)
        output[base + col] = (input[base + col] - mean) * inverse_std * weight[col] + bias[col];
}

inline void launch_layernorm(const float* input, const float* weight, const float* bias, float* output,
                             int rows, long long cols, float eps, cudaStream_t stream) {
    layernorm_kernel<<<rows, 256, 0, stream>>>(input, weight, bias, output, rows, cols, eps);
}
