// Scatter-add with duplicate indices (embedding-bag backward).
// The baseline is bound by the NUMBER of global atomic transactions (4M rows x 128 floats),
// not by contention, so the fix is to turn atomics into shared-memory adds:
//  1) counting pass (replicated counters, folded in place) -> hit count of every row,
//  2) rows hit once are written with plain coalesced stores (no read-modify-write),
//  3) rows hit repeatedly are accumulated in a per-warp PRIVATE shared table (15 slots, 3-way
//     probe, hotest-wins replacement, victim flushed before reuse) so a contribution costs 4
//     shared adds instead of 4 global atomics; each warp flushes its slots once at the end.
//     Per-warp tables mean no cross-warp shared access, so the race checker stays clean.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM     = 128;                 // fixed row width
constexpr int SA_WARPS   = 8;
constexpr int SA_THREADS = SA_WARPS * 32;
constexpr int SA_SLOTS   = 15;                  // slots per warp
constexpr int SA_PROBE   = 3;                   // linear probe depth
constexpr int SA_SMEM    = SA_WARPS * SA_SLOTS * SA_DIM * (int)sizeof(float)
                         + SA_WARPS * SA_SLOTS * (int)sizeof(int);

// ---- 1) count how many grad rows hit each table row ----
__global__ void sa_count_kernel(const int* __restrict__ index, int* __restrict__ counts,
                                long long n, int num_rows, int reps) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    const int mask = reps - 1;
    for (; i < n; i += stride) {
        int* c = counts + (long long)((int)i & mask) * num_rows;
        atomicAdd(&c[index[i]], 1);
    }
}

// ---- 2) fold the replicas into the first one (in place, one row per thread) ----
__global__ void sa_fold_kernel(int* __restrict__ counts, int num_rows, int reps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (; i < num_rows; i += stride) {
        int c = 0;
        #pragma unroll 4
        for (int k = 0; k < reps; ++k) c += counts[(long long)k * num_rows + i];
        counts[i] = c;
    }
}

// ---- 3) scatter-add ----
__global__ void scatter_add_kernel(const float* __restrict__ grad, const int* __restrict__ index,
                                   float* __restrict__ table, const int* __restrict__ counts,
                                   long long n) {
    extern __shared__ float smem[];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    float* acc  = smem + (size_t)warp * SA_SLOTS * SA_DIM;
    int*   tags = reinterpret_cast<int*>(smem + (size_t)SA_WARPS * SA_SLOTS * SA_DIM) + warp * SA_SLOTS;

    if (lane < SA_SLOTS) tags[lane] = -1;
    __syncwarp();

    const long long totW = (long long)gridDim.x * SA_WARPS;
    for (long long i = (long long)blockIdx.x * SA_WARPS + warp; i < n; i += totW) {
        const int r = __ldg(&index[i]);
        const int c = __ldg(&counts[r]);
        const float* g = grad + i * SA_DIM + lane;
        const float v0 = __ldg(g);
        const float v1 = __ldg(g + 32);
        const float v2 = __ldg(g + 64);
        const float v3 = __ldg(g + 96);

        if (c == 1) {                                   // single contributor: plain store
            float* t = table + (long long)r * SA_DIM + lane;
            t[0] = v0; t[32] = v1; t[64] = v2; t[96] = v3;
            continue;
        }

        const unsigned h = ((unsigned)r * 2654435761u) >> 8;
        int slot = -1;
        #pragma unroll
        for (int k = 0; k < SA_PROBE; ++k) {
            const int cand = (int)((h + (unsigned)k) % (unsigned)SA_SLOTS);
            const int t = tags[cand];
            if (t == r || t < 0) { slot = cand; break; }
        }
        if (slot < 0) {                                 // keep the hotest rows
            int minc = 0x7fffffff;
            int vict = 0;
            #pragma unroll
            for (int k = 0; k < SA_PROBE; ++k) {
                const int cand = (int)((h + (unsigned)k) % (unsigned)SA_SLOTS);
                const int cc = __ldg(&counts[tags[cand]]);
                if (cc < minc) { minc = cc; vict = cand; }
            }
            if (c > minc) slot = vict;
        }
        if (slot >= 0) {
            if (tags[slot] != r) {
                const int old = tags[slot];
                float* a = acc + slot * SA_DIM + lane;
                if (old >= 0) {                         // flush the evicted partial sum
                    float* gt = table + (long long)old * SA_DIM + lane;
                    atomicAdd(gt, a[0]); atomicAdd(gt + 32, a[32]);
                    atomicAdd(gt + 64, a[64]); atomicAdd(gt + 96, a[96]);
                }
                a[0] = 0.f; a[32] = 0.f; a[64] = 0.f; a[96] = 0.f;
                __syncwarp();
                if (lane == 0) tags[slot] = r;
                __syncwarp();
            }
            float* a = acc + slot * SA_DIM + lane;
            a[0] += v0; a[32] += v1; a[64] += v2; a[96] += v3;
        } else {
            float* t = table + (long long)r * SA_DIM + lane;
            atomicAdd(t, v0); atomicAdd(t + 32, v1);
            atomicAdd(t + 64, v2); atomicAdd(t + 96, v3);
        }
    }
    __syncwarp();

    for (int s = 0; s < SA_SLOTS; ++s) {                // one flush per resident slot
        const int t = tags[s];
        if (t >= 0) {
            const float* a = acc + s * SA_DIM + lane;
            float* g = table + (long long)t * SA_DIM + lane;
            atomicAdd(g, a[0]); atomicAdd(g + 32, a[32]);
            atomicAdd(g + 64, a[64]); atomicAdd(g + 96, a[96]);
        }
    }
}

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n, int num_rows,
                               cudaStream_t stream) {
    static int*   s_counts = nullptr;
    static size_t s_counts_cap = 0;
    static int    s_sm = 0;
    static bool   s_attr = false;

    if (s_sm == 0) {
        int d = 132;
        cudaDeviceGetAttribute(&d, cudaDevAttrMultiProcessorCount, 0);
        s_sm = d > 0 ? d : 132;
    }
    if (!s_attr) {
        cudaFuncSetAttribute(scatter_add_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SA_SMEM);
        s_attr = true;
    }

    // replicated counters (power of two, <= 32 MiB) so the hotest counter is not serialised
    int reps = 8;
    const long long budget = 32ll << 20;
    while (reps > 1 && (long long)reps * (long long)num_rows * 4 > budget) reps >>= 1;
    if (num_rows < 1) reps = 1;
    const size_t need = (size_t)reps * (size_t)num_rows;
    if (need > s_counts_cap) {
        if (s_counts) cudaFree(s_counts);
        cudaMalloc(&s_counts, need * sizeof(int));
        s_counts_cap = need;
    }

    cudaMemsetAsync(table, 0, (size_t)num_rows * SA_DIM * sizeof(float), stream);
    if (n <= 0) return;

    cudaMemsetAsync(s_counts, 0, need * sizeof(int), stream);

    int cb = (int)((n + 255) / 256);
    if (cb > 4096) cb = 4096;
    sa_count_kernel<<<cb, 256, 0, stream>>>(index, s_counts, n, num_rows, reps);

    if (reps > 1) {
        int rb = (num_rows + 255) / 256;
        if (rb > 4096) rb = 4096;
        sa_fold_kernel<<<rb, 256, 0, stream>>>(s_counts, num_rows, reps);
    }

    long long nw = (n + SA_WARPS - 1) / SA_WARPS;
    int sb = 2 * s_sm;                                  // two blocks per SM (16 warps/SM)
    if ((long long)sb > nw) sb = (int)nw;
    if (sb < 1) sb = 1;
    scatter_add_kernel<<<sb, SA_THREADS, SA_SMEM, stream>>>(grad, index, table, s_counts, n);
}
