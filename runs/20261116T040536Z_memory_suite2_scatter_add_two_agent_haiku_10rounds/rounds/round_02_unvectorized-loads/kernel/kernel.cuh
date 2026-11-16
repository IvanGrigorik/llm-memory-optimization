#pragma once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM = 128;   // row width
constexpr int SA_WARPS = 8;   // warps per block (256 threads)

// Warp-per-row scatter-add. Each lane loads one float4 of the grad row (coalesced 512 B, 16-B vector loads),
// four rows are loaded per warp before their atomics. The float4 is staged through shared memory so the
// atomics stay coalesced (lane l hits consecutive floats), which keeps L2 atomic sector traffic at the baseline level.
__global__ void scatter_add_kernel(const float* __restrict__ grad, const int* __restrict__ index,
                                   float* __restrict__ table, long long n) {
    __shared__ float4 stage[SA_WARPS][32];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const long long totalWarps = static_cast<long long>(gridDim.x) * SA_WARPS;
    const long long first = static_cast<long long>(blockIdx.x) * SA_WARPS + warp;
    const float4* grad4 = reinterpret_cast<const float4*>(grad);

    for (long long base = first; base < n; base += 4 * totalWarps) {
        float4 v[4];
        int idx[4];
        bool ok[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const long long r = base + j * totalWarps;
            ok[j] = r < n;
            if (ok[j]) {
                v[j] = grad4[r * 32 + lane];
                idx[j] = index[r];
            }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (ok[j]) {
                stage[warp][lane] = v[j];
                __syncwarp();
                const float* s = reinterpret_cast<const float*>(stage[warp]);
                float* dst = table + static_cast<std::size_t>(idx[j]) * SA_DIM;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    atomicAdd(dst + k * 32 + lane, s[k * 32 + lane]);
                }
                __syncwarp();
            }
        }
    }
}

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n, int num_rows,
                               cudaStream_t stream) {
    cudaMemsetAsync(table, 0, static_cast<std::size_t>(num_rows) * SA_DIM * sizeof(float), stream);
    if (n <= 0) return;
    long long blocks = (n + SA_WARPS - 1) / SA_WARPS;
    if (blocks > 1024) blocks = 1024;
    scatter_add_kernel<<<static_cast<unsigned>(blocks), SA_WARPS * 32, 0, stream>>>(grad, index, table, n);
}
