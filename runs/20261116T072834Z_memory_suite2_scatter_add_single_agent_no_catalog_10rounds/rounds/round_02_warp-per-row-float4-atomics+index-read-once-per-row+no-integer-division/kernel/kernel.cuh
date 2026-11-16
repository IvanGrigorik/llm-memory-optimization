// Plumbing probe: the original atomic scatter-add, but one warp handles one grad row with float4 accesses
// (index read once per row instead of once per element, no integer division).
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

constexpr int SA_DIM = 128;
constexpr int SA_BLOCK = 256;

// One warp per grad row: 32 lanes x float4 == 128 floats.
__global__ void scatter_add_kernel(const float* __restrict__ grad, const int* __restrict__ index,
                                   float* __restrict__ table, long long n) {
    const int lane = threadIdx.x & 31;
    const int nwarp = blockDim.x >> 5;
    const long long stride = (long long)gridDim.x * nwarp;
    const float4* g4 = reinterpret_cast<const float4*>(grad);
    long long row = (long long)blockIdx.x * nwarp + (threadIdx.x >> 5);
    for (; row < n; row += stride) {
        const int r = index[row];
        const float4 v = g4[row * (SA_DIM / 4) + lane];
        float* t = table + (size_t)r * SA_DIM + lane * 4;
        atomicAdd(t + 0, v.x);
        atomicAdd(t + 1, v.y);
        atomicAdd(t + 2, v.z);
        atomicAdd(t + 3, v.w);
    }
}

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n, int num_rows,
                               cudaStream_t stream) {
    if (num_rows <= 0) return;
    cudaMemsetAsync(table, 0, (size_t)num_rows * SA_DIM * sizeof(float), stream);
    long long g = (n + SA_BLOCK / 32 - 1) / (SA_BLOCK / 32);
    unsigned grid = (unsigned)(g > 65535 ? 65535 : (g < 1 ? 1 : g));
    scatter_add_kernel<<<grid, SA_BLOCK, 0, stream>>>(grad, index, table, n);
}
