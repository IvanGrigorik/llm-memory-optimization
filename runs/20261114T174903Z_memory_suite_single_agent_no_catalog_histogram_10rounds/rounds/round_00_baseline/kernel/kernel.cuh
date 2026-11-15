// Baseline integer histogram. Only this file is editable.
#pragma once
#include <cuda_runtime.h>

// One thread per input element, one global atomicAdd per element. Every
// increment of a popular bin contends for the same L2 address.
__global__ void histogram_kernel(const int* __restrict__ data, unsigned int* __restrict__ hist, long long n) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) atomicAdd(&hist[data[i]], 1u);
}

inline void launch_histogram(const int* data, unsigned int* hist, long long n, int num_bins, cudaStream_t stream) {
    cudaMemsetAsync(hist, 0, static_cast<size_t>(num_bins) * sizeof(unsigned int), stream);
    if (n == 0) return;
    const long long blocks = (n + 255) / 256;
    histogram_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(data, hist, n);
}
