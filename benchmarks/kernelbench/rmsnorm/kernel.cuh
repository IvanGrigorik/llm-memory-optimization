// Straightforward CUDA starting implementation for KernelBench level 1 task 36.
// Only this file may be edited by the optimization agents.
#pragma once
#include <cuda_runtime.h>
#include <cmath>

// Input layout: [batch][features][inner], contiguous float32. RMS is taken over
// the features dimension for every (batch, inner) position.

// One thread per (batch, inner) position computes 1/rms into a temporary buffer.
__global__ void rms_stats_kernel(const float* input, float* inverse_rms, int batch, int features,
                                 long long inner, float eps) {
    const long long position = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (position >= (long long)batch * inner) return;
    const long long b = position / inner, i = position % inner;
    float squares = 0.0f;
    for (int f = 0; f < features; ++f) {
        const float v = input[(b * features + f) * inner + i];
        squares += v * v;
    }
    inverse_rms[position] = 1.0f / sqrtf(squares / float(features) + eps);
}

// One thread per element divides by the RMS of its position.
__global__ void rmsnorm_kernel(const float* input, const float* inverse_rms, float* output,
                               int batch, int features, long long inner) {
    const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= (long long)batch * features * inner) return;
    const long long i = index % inner, b = index / (inner * features);
    output[index] = input[index] * inverse_rms[b * inner + i];
}

inline void launch_rmsnorm(const float* input, float* output, int batch, int features,
                           long long inner, float eps, cudaStream_t stream) {
    const long long positions = (long long)batch * inner;
    const long long elements = positions * features;
    float* inverse_rms = nullptr;
    if (cudaMallocAsync(&inverse_rms, positions * sizeof(float), stream) != cudaSuccess) return;
    rms_stats_kernel<<<(positions + 255) / 256, 256, 0, stream>>>(input, inverse_rms, batch, features, inner, eps);
    rmsnorm_kernel<<<(elements + 255) / 256, 256, 0, stream>>>(input, inverse_rms, output, batch, features, inner);
    cudaFreeAsync(inverse_rms, stream);
}
