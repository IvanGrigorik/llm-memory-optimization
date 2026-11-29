// Baseline scatter-add (embedding-bag backward). Only this file is editable.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM = 128;  // row width

// One thread per grad element, one global float atomicAdd each. Reads are coalesced, but every contribution to a
// hot row contends for the same 512 bytes of the table.
__global__ void scatter_add_kernel(const float* __restrict__ grad, const int* __restrict__ index,
                                   float* __restrict__ table, long long n) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n * SA_DIM) return;
    const long long row = i / SA_DIM;
    const int d = static_cast<int>(i % SA_DIM);
    atomicAdd(&table[static_cast<std::size_t>(index[row]) * SA_DIM + d], grad[i]);
}

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n, int num_rows,
                               cudaStream_t stream) {
    cudaMemsetAsync(table, 0, static_cast<std::size_t>(num_rows) * SA_DIM * sizeof(float), stream);
    const long long threads = n * SA_DIM;
    scatter_add_kernel<<<static_cast<unsigned>((threads + 255) / 256), 256, 0, stream>>>(grad, index, table, n);
}
