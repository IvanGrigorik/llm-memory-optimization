#pragma once
#include <cuda_runtime.h>
#include <cstddef>

// Correct but deliberately strided across each warp: a useful memory diagnosis.
__global__ void vector_add_kernel(const float* a, const float* b, float* out, std::size_t n) {
    std::size_t i = static_cast<std::size_t>(threadIdx.x) * gridDim.x + blockIdx.x;
    const std::size_t stride = static_cast<std::size_t>(blockDim.x) * gridDim.x;
    for (; i < n; i += stride) out[i] = a[i] + b[i];
}

inline void launch_vector_add(const float* a, const float* b, float* out, std::size_t n) {
    const unsigned blocks = static_cast<unsigned>((n + 255) / 256);
    vector_add_kernel<<<blocks, 256>>>(a, b, out, n);
}
