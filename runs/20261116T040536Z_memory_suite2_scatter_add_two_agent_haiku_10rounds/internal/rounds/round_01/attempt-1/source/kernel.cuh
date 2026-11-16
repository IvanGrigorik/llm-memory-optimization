// Scatter-add (embedding-bag backward), warp-per-row version.
// Each warp handles one 128-float row with one float4 per lane (16-B vector loads).
// Four rows per warp are loaded before their atomics so several loads are in flight.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM = 128;  // row width
constexpr int SA_THREADS = 256;
constexpr int SA_ROWS_PER_WARP_ITER = 4;

__global__ void __launch_bounds__(SA_THREADS)
scatter_add_kernel(const float* __restrict__ grad, const int* __restrict__ index,
                   float* __restrict__ table, long long n) {
    const int lane = threadIdx.x & 31;
    const long long warps_per_block = SA_THREADS / 32;
    const long long gwarp = static_cast<long long>(blockIdx.x) * warps_per_block + (threadIdx.x >> 5);
    const long long total_warps = static_cast<long long>(gridDim.x) * warps_per_block;
    const long long stride = total_warps * SA_ROWS_PER_WARP_ITER;

    for (long long r0 = gwarp * SA_ROWS_PER_WARP_ITER; r0 < n; r0 += stride) {
        float4 g[SA_ROWS_PER_WARP_ITER];
        int idx[SA_ROWS_PER_WARP_ITER];
        // Issue all loads first so they overlap.
#pragma unroll
        for (int k = 0; k < SA_ROWS_PER_WARP_ITER; ++k) {
            const long long r = r0 + k;
            if (r < n) {
                idx[k] = index[r];
                g[k] = reinterpret_cast<const float4*>(grad)[r * (SA_DIM / 4) + lane];
            }
        }
#pragma unroll
        for (int k = 0; k < SA_ROWS_PER_WARP_ITER; ++k) {
            const long long r = r0 + k;
            if (r < n) {
                float* dst = table + static_cast<std::size_t>(idx[k]) * SA_DIM + lane * 4;
                atomicAdd(dst + 0, g[k].x);
                atomicAdd(dst + 1, g[k].y);
                atomicAdd(dst + 2, g[k].z);
                atomicAdd(dst + 3, g[k].w);
            }
        }
    }
}

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n, int num_rows,
                               cudaStream_t stream) {
    cudaMemsetAsync(table, 0, static_cast<std::size_t>(num_rows) * SA_DIM * sizeof(float), stream);
    if (n <= 0) return;
    const long long rows_per_block = (SA_THREADS / 32) * SA_ROWS_PER_WARP_ITER;
    long long blocks = (n + rows_per_block - 1) / rows_per_block;
    const long long cap = 142LL * 8;  // enough resident warps; grid-stride covers the rest
    if (blocks > cap) blocks = cap;
    scatter_add_kernel<<<static_cast<unsigned>(blocks), SA_THREADS, 0, stream>>>(grad, index, table, n);
}