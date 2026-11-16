#pragma once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM = 128;   // row width
constexpr int SA_TILE = 64;   // grad rows per tile; duplicate indices are merged inside the tile
constexpr int SA_THREADS = 256;
constexpr int SA_STAGES = 3;  // cp.async pipeline depth
constexpr int SA_GRAD_F4 = SA_TILE * SA_DIM / 4;        // 2048 float4 per stage
constexpr int SA_F4_PER_THREAD = SA_GRAD_F4 / SA_THREADS;  // 8
constexpr std::size_t SA_SMEM_BYTES =
    static_cast<std::size_t>(SA_STAGES) * (SA_GRAD_F4 * 16 + SA_TILE * 4) + SA_TILE * 8 + 16;

__device__ __forceinline__ void sa_cp_async16(void* smem, const void* gmem, bool pred) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    int sz = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gmem), "r"(sz) : "memory");
}

__device__ __forceinline__ void sa_cp_async4(void* smem, const void* gmem, bool pred) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    int sz = pred ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(s), "l"(gmem), "r"(sz) : "memory");
}

__device__ __forceinline__ void sa_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template <int N>
__device__ __forceinline__ void sa_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

// Asynchronously stage one tile of grad rows and indices into shared memory.
__device__ __forceinline__ void sa_issue_tile(float4* sg, int* si, const float4* g4, const int* index,
                                              long long n, long long tile, int tid) {
    const long long row0 = tile * SA_TILE;
    const long long rem = n - row0;
    const int nvalid = static_cast<int>(rem < SA_TILE ? rem : SA_TILE);
    const int nf4 = nvalid * (SA_DIM / 4);
#pragma unroll
    for (int k = 0; k < SA_F4_PER_THREAD; ++k) {
        const int f = tid + k * SA_THREADS;
        const bool p = f < nf4;
        const float4* src = p ? (g4 + row0 * (SA_DIM / 4) + f) : g4;
        sa_cp_async16(sg + f, src, p);
    }
    if (tid < SA_TILE) {
        const bool p = tid < nvalid;
        const int* src = p ? (index + row0 + tid) : index;
        sa_cp_async4(si + tid, src, p);
    }
}

// Persistent blocks, grid-stride over 64-row tiles, 3-stage cp.async pipeline.
// Each tile: 64-bit membership mask per row (duplicates), leader sums its group and
// issues one global atomic per (group, column).
__global__ void __launch_bounds__(SA_THREADS, 1)
scatter_add_kernel(const float* __restrict__ grad, const int* __restrict__ index,
                   float* __restrict__ table, long long n) {
    extern __shared__ __align__(16) unsigned char sa_smem[];
    float4* s_grad = reinterpret_cast<float4*>(sa_smem);
    int* s_idx = reinterpret_cast<int*>(sa_smem + SA_STAGES * SA_GRAD_F4 * 16);
    unsigned long long* s_mask =
        reinterpret_cast<unsigned long long*>(sa_smem + SA_STAGES * (SA_GRAD_F4 * 16 + SA_TILE * 4));

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const long long numTiles = (n + SA_TILE - 1) / SA_TILE;
    const long long stride = gridDim.x;
    const float4* g4 = reinterpret_cast<const float4*>(grad);

    // Prologue: fill the first S-1 stages.
#pragma unroll
    for (int s = 0; s < SA_STAGES - 1; ++s) {
        const long long t = static_cast<long long>(blockIdx.x) + s * stride;
        if (t < numTiles)
            sa_issue_tile(s_grad + s * SA_GRAD_F4, s_idx + s * SA_TILE, g4, index, n, t, tid);
        sa_commit();
    }

    int it = 0;
    for (long long tile = blockIdx.x; tile < numTiles; tile += stride, ++it) {
        const int cur = it % SA_STAGES;
        const int nxt = (it + SA_STAGES - 1) % SA_STAGES;
        const long long nt = tile + (SA_STAGES - 1) * stride;
        // Prefetch into the stage consumed in the previous iteration (protected by end barrier).
        if (nt < numTiles)
            sa_issue_tile(s_grad + nxt * SA_GRAD_F4, s_idx + nxt * SA_TILE, g4, index, n, nt, tid);
        sa_commit();
        sa_wait<SA_STAGES - 1>();
        __syncthreads();

        const long long rem = n - tile * SA_TILE;
        const int nvalid = static_cast<int>(rem < SA_TILE ? rem : SA_TILE);
        const float* gs = reinterpret_cast<const float*>(s_grad + cur * SA_GRAD_F4);
        const int* si = s_idx + cur * SA_TILE;

        // Membership mask of row tid; leader = lowest set bit.
        if (tid < SA_TILE) {
            unsigned long long m = 0ull;
            if (tid < nvalid) {
                const int key = si[tid];
                for (int k = 0; k < nvalid; ++k) {
                    if (si[k] == key) m |= 1ull << k;
                }
                const bool leader = (m & ((1ull << tid) - 1ull)) == 0ull;
                if (!leader) m = 0ull;
            }
            s_mask[tid] = m;
        }
        __syncthreads();

        // Warp w handles leaders w, w+8, ...; lane owns columns lane, lane+32, lane+64, lane+96.
        for (int L = warp; L < nvalid; L += SA_THREADS / 32) {
            unsigned long long m = s_mask[L];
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
            float* dst = table + static_cast<std::size_t>(si[L]) * SA_DIM + lane;
            atomicAdd(dst, a0);
            atomicAdd(dst + 32, a1);
            atomicAdd(dst + 64, a2);
            atomicAdd(dst + 96, a3);
        }
        __syncthreads();
    }
    sa_wait<0>();
}

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n, int num_rows,
                               cudaStream_t stream) {
    cudaMemsetAsync(table, 0, static_cast<std::size_t>(num_rows) * SA_DIM * sizeof(float), stream);
    if (n <= 0) return;
    cudaFuncSetAttribute(scatter_add_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(SA_SMEM_BYTES));
    int device = 0;
    int sms = 142;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    const long long tiles = (n + SA_TILE - 1) / SA_TILE;
    long long blocks = tiles < sms ? tiles : sms;
    if (blocks < 1) blocks = 1;
    scatter_add_kernel<<<static_cast<unsigned>(blocks), SA_THREADS, SA_SMEM_BYTES, stream>>>(grad, index, table, n);
}
