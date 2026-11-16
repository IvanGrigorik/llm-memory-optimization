#pragma once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM = 128;   // row width
constexpr int SA_TILE = 64;   // grad rows per block; duplicate indices are merged inside the tile
constexpr int SA_THREADS = 256;
constexpr int SA_F4_PER_THREAD = SA_TILE * SA_DIM / 4 / SA_THREADS;  // 8

// Each block stages a tile of 64 grad rows in shared memory. Each row gets a 64-bit mask of the tile rows that
// share its index (broadcast-only shared reads, no bank conflicts); the leader of each group sums its members
// in registers and issues one global atomic per (group, column).
__global__ void __launch_bounds__(SA_THREADS)
scatter_add_kernel(const float* __restrict__ grad, const int* __restrict__ index,
                   float* __restrict__ table, long long n) {
    __shared__ float4 s_grad[SA_TILE * SA_DIM / 4];
    __shared__ int s_idx[SA_TILE];
    __shared__ unsigned long long s_mask[SA_TILE];

    const int tid = threadIdx.x;
    const long long row0 = static_cast<long long>(blockIdx.x) * SA_TILE;
    const int nvalid = static_cast<int>(n - row0 < SA_TILE ? n - row0 : SA_TILE);
    const int nf4 = nvalid * (SA_DIM / 4);
    const float4* g4 = reinterpret_cast<const float4*>(grad) + row0 * (SA_DIM / 4);

    // Issue all grad loads up front (16 B per thread each) for memory-level parallelism.
    float4 v[SA_F4_PER_THREAD];
#pragma unroll
    for (int k = 0; k < SA_F4_PER_THREAD; ++k) {
        const int f = tid + k * SA_THREADS;
        v[k] = (f < nf4) ? __ldg(g4 + f) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    if (tid < SA_TILE) s_idx[tid] = (tid < nvalid) ? index[row0 + tid] : -1;
#pragma unroll
    for (int k = 0; k < SA_F4_PER_THREAD; ++k) s_grad[tid + k * SA_THREADS] = v[k];
    __syncthreads();

    // Membership mask of row tid (all rows with the same index); leader = lowest set bit.
    if (tid < SA_TILE) {
        unsigned long long m = 0ull;
        if (tid < nvalid) {
            const int key = s_idx[tid];
            for (int k = 0; k < nvalid; ++k) {
                if (s_idx[k] == key) m |= 1ull << k;
            }
            const bool leader = (m & ((1ull << tid) - 1ull)) == 0ull;
            if (!leader) m = 0ull;
        }
        s_mask[tid] = m;
    }
    __syncthreads();

    // Warp w handles leaders L = w, w+8, ...; lane owns columns lane, lane+32, lane+64, lane+96.
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* gs = reinterpret_cast<const float*>(s_grad);
    for (int L = warp; L < nvalid; L += SA_THREADS / 32) {
        unsigned long long m = s_mask[L];  // warp-uniform broadcast read
        if (m == 0ull) continue;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        while (m) {
            const int j = __ffsll(static_cast<long long>(m)) - 1;
            m &= m - 1ull;
            const float* r = gs + j * SA_DIM + lane;
            a0 += r[0];
            a1 += r[32];
            a2 += r[64];
            a3 += r[96];
        }
        float* dst = table + static_cast<std::size_t>(s_idx[L]) * SA_DIM + lane;
        atomicAdd(dst, a0);
        atomicAdd(dst + 32, a1);
        atomicAdd(dst + 64, a2);
        atomicAdd(dst + 96, a3);
    }
}

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n, int num_rows,
                               cudaStream_t stream) {
    cudaMemsetAsync(table, 0, static_cast<std::size_t>(num_rows) * SA_DIM * sizeof(float), stream);
    if (n <= 0) return;
    const long long blocks = (n + SA_TILE - 1) / SA_TILE;
    scatter_add_kernel<<<static_cast<unsigned>(blocks), SA_THREADS, 0, stream>>>(grad, index, table, n);
}
