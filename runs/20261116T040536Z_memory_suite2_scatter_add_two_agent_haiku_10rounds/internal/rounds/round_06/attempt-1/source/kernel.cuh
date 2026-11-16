#pragma once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM = 128;   // row width
constexpr int SA_TILE = 128;  // grad rows per block (was 64): more duplicate merging per tile
constexpr int SA_THREADS = 512;
constexpr int SA_WARPS = SA_THREADS / 32;
constexpr int SA_F4_PER_THREAD = SA_TILE * SA_DIM / 4 / SA_THREADS;  // 8
constexpr size_t SA_SMEM_BYTES = SA_TILE * SA_DIM * sizeof(float) + SA_TILE * sizeof(int)
                                 + SA_TILE * 2 * sizeof(unsigned long long);  // 68096 B

// Each block stages a tile of 128 grad rows in dynamic shared memory. Each row gets a 128-bit membership mask
// (two 64-bit words) of the tile rows sharing its index. The leader of each group sums its members in registers
// and issues one global atomic per (group, column). Larger tile = more hot-row merging = fewer hot-row atomics.
__global__ void __launch_bounds__(SA_THREADS)
scatter_add_kernel(const float* __restrict__ grad, const int* __restrict__ index,
                   float* __restrict__ table, long long n) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float4* s_grad = reinterpret_cast<float4*>(smem_raw);
    int4* s_idx4 = reinterpret_cast<int4*>(smem_raw + SA_TILE * SA_DIM * sizeof(float));
    int* s_idx = reinterpret_cast<int*>(s_idx4);
    unsigned long long* s_mask = reinterpret_cast<unsigned long long*>(
        smem_raw + SA_TILE * SA_DIM * sizeof(float) + SA_TILE * sizeof(int));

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

    // Membership mask of row tid (128 bits); leader = lowest set bit. Broadcast int4 reads of s_idx.
    if (tid < SA_TILE) {
        unsigned long long lo = 0ull, hi = 0ull;
        if (tid < nvalid) {
            const int key = s_idx[tid];
#pragma unroll
            for (int c = 0; c < SA_TILE / 4; ++c) {
                const int4 q = s_idx4[c];
                const unsigned bits = (unsigned)(q.x == key) | ((unsigned)(q.y == key) << 1) |
                                      ((unsigned)(q.z == key) << 2) | ((unsigned)(q.w == key) << 3);
                if (c < 16) lo |= static_cast<unsigned long long>(bits) << (4 * c);
                else        hi |= static_cast<unsigned long long>(bits) << (4 * (c - 16));
            }
            bool leader;
            if (tid < 64) leader = (lo & ((1ull << tid) - 1ull)) == 0ull;
            else          leader = (lo == 0ull) && ((hi & ((1ull << (tid - 64)) - 1ull)) == 0ull);
            if (!leader) { lo = 0ull; hi = 0ull; }
        }
        s_mask[2 * tid] = lo;
        s_mask[2 * tid + 1] = hi;
    }
    __syncthreads();

    // Warp w handles leaders L = w, w+SA_WARPS, ...; lane owns columns lane, lane+32, lane+64, lane+96.
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* gs = reinterpret_cast<const float*>(s_grad);
    for (int L = warp; L < nvalid; L += SA_WARPS) {
        unsigned long long mlo = s_mask[2 * L];  // warp-uniform broadcast reads
        unsigned long long mhi = s_mask[2 * L + 1];
        if ((mlo | mhi) == 0ull) continue;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        while (mlo) {
            const int j = __ffsll(static_cast<long long>(mlo)) - 1;
            mlo &= mlo - 1ull;
            const float* r = gs + j * SA_DIM + lane;
            a0 += r[0];
            a1 += r[32];
            a2 += r[64];
            a3 += r[96];
        }
        while (mhi) {
            const int j = 64 + __ffsll(static_cast<long long>(mhi)) - 1;
            mhi &= mhi - 1ull;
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
    cudaFuncSetAttribute(scatter_add_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(SA_SMEM_BYTES));
    const long long blocks = (n + SA_TILE - 1) / SA_TILE;
    scatter_add_kernel<<<static_cast<unsigned>(blocks), SA_THREADS, SA_SMEM_BYTES, stream>>>(grad, index, table, n);
}
