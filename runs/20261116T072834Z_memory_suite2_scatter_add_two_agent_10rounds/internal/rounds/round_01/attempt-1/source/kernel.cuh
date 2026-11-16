// Scatter-add (embedding-bag backward) with duplicate indices.
// Changed vs round 0: no longer one global atomic per element. Each block now
//   1) loads a tile of SA_TILE indices and bitonic-sorts (index, row) pairs in shared memory,
//   2) has each warp scan a contiguous slice of the sorted tile, accumulating equal-index runs in
//      registers (float4 per lane = one 512 B grad row per warp load) and issuing one vector of four
//      global atomicAdds per run. A hot row is therefore touched once per tile instead of once per
//      grad row, and every global access is a 16 B float4 load.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM     = 128;                       // fixed row width
constexpr int SA_TILE    = 2048;                      // rows per sorted tile (power of two)
constexpr int SA_THREADS = 512;
constexpr int SA_WARPS   = SA_THREADS / 32;
constexpr int SA_CHUNK   = SA_TILE / SA_WARPS;        // sorted elements scanned per warp
constexpr int SA_SENT    = 0x7fffffff;                // padding key, sorts to the end

__device__ __forceinline__ float4 sa_row(const float* __restrict__ grad, long long base, int off, int lane) {
    return *reinterpret_cast<const float4*>(grad + (base + off) * SA_DIM + 4 * lane);
}

// one vector of atomics per reduced run (all lanes carry the same key)
__device__ __forceinline__ void sa_emit(int key, float4 acc, int lane, float* __restrict__ table) {
    if (key == SA_SENT) return;
    float* dst = table + static_cast<std::size_t>(key) * SA_DIM + 4 * lane;
    atomicAdd(dst + 0, acc.x);
    atomicAdd(dst + 1, acc.y);
    atomicAdd(dst + 2, acc.z);
    atomicAdd(dst + 3, acc.w);
}

__global__ void __launch_bounds__(SA_THREADS)
scatter_add_kernel(const float* __restrict__ grad, const int* __restrict__ index,
                   float* __restrict__ table, long long n) {
    __shared__ int skey[SA_TILE];
    __shared__ int sval[SA_TILE];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const long long base = static_cast<long long>(blockIdx.x) * SA_TILE;
    const long long lim  = base + SA_TILE;
    const long long end  = lim < n ? lim : n;
    const int count = static_cast<int>(end - base);

    for (int i = tid; i < SA_TILE; i += SA_THREADS) {
        if (i < count) { skey[i] = index[base + i]; sval[i] = i; }
        else           { skey[i] = SA_SENT;         sval[i] = 0; }  // sval 0 keeps gathers in range
    }
    __syncthreads();

    // bitonic sort of (skey, sval) by key
    for (int size = 2; size <= SA_TILE; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < SA_TILE; i += SA_THREADS) {
                const int ixj = i ^ stride;
                if (ixj > i) {
                    const bool asc = ((i & size) == 0);
                    const int a = skey[i], b = skey[ixj];
                    if ((a > b) == asc) {
                        skey[i] = b; skey[ixj] = a;
                        const int t = sval[i]; sval[i] = sval[ixj]; sval[ixj] = t;
                    }
                }
            }
            __syncthreads();
        }
    }

    // each warp reduces its own slice of the sorted tile
    const int j0   = warp * SA_CHUNK;
    const int jend = j0 + SA_CHUNK;

    int cur = skey[j0];
    float4 acc = sa_row(grad, base, sval[j0], lane);

    int j = j0 + 1;
    float4 g = sa_row(grad, base, sval[j < jend ? j : j0], lane);
    while (j < jend) {
        const int k  = skey[j];
        const int jn = j + 1;
        const float4 gn = sa_row(grad, base, sval[jn < jend ? jn : j0], lane);
        if (k == cur) {
            acc.x += g.x; acc.y += g.y; acc.z += g.z; acc.w += g.w;
        } else {
            sa_emit(cur, acc, lane, table);
            cur = k; acc = g;
        }
        g = gn;
        j = jn;
    }
    sa_emit(cur, acc, lane, table);
}

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n, int num_rows,
                               cudaStream_t stream) {
    cudaMemsetAsync(table, 0, static_cast<std::size_t>(num_rows) * SA_DIM * sizeof(float), stream);
    if (n <= 0) return;
    const long long blocks = (n + SA_TILE - 1) / SA_TILE;
    scatter_add_kernel<<<static_cast<unsigned>(blocks), SA_THREADS, 0, stream>>>(grad, index, table, n);
}
