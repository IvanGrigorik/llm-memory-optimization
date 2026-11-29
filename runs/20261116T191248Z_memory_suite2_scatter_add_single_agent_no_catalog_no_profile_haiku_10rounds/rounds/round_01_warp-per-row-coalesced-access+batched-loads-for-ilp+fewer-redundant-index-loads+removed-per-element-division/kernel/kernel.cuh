// Scatter-add (embedding-bag backward). Warp per grad row: lanes cover 128 columns coalesced
// (4 loads per lane issued before the atomics for memory-level parallelism); one index load per warp.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM = 128;  // row width

__global__ void scatter_add_kernel(const float* __restrict__ grad, const int* __restrict__ index,
                                   float* __restrict__ table, long long n) {
    const int lane = threadIdx.x & 31;
    const long long warp = static_cast<long long>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const long long nwarps = static_cast<long long>(gridDim.x) * (blockDim.x >> 5);
    for (long long row = warp; row < n; row += nwarps) {
        const int idx = index[row];
        const float* g = grad + row * SA_DIM + lane;
        // issue all loads first
        float v0 = g[0], v1 = g[32], v2 = g[64], v3 = g[96];
        float* t = table + static_cast<std::size_t>(idx) * SA_DIM + lane;
        atomicAdd(t, v0);
        atomicAdd(t + 32, v1);
        atomicAdd(t + 64, v2);
        atomicAdd(t + 96, v3);
    }
}

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n, int num_rows,
                               cudaStream_t stream) {
    cudaMemsetAsync(table, 0, static_cast<std::size_t>(num_rows) * SA_DIM * sizeof(float), stream);
    if (n <= 0) return;
    const long long blocks = (n * 32 + 255) / 256;  // one warp per row, 8 warps per block
    scatter_add_kernel<<<static_cast<unsigned>(blocks), 256, 0, stream>>>(grad, index, table, n);
}
