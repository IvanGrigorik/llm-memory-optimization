// Scatter-add with duplicate indices (embedding-bag backward).
// Changes vs baseline:
//  1) counting pass (replicated counters, folded in place with a grid-stride loop) so every
//     table row knows how many grad rows hit it,
//  2) rows hit once are written with plain coalesced stores (no read-modify-write),
//  3) the hotest rows are accumulated in a per-block, lock-free, insert-only shared table
//     (64 slots, 4 probes, slot published only after the accumulator is cleared) and flushed
//     once per block, removing the serialised global atomics on the hottest rows.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM     = 128;                 // fixed row width
constexpr int SA_WARPS   = 8;                   // warps per block
constexpr int SA_THREADS = SA_WARPS * 32;
constexpr int SA_SLOTS   = 64;                  // shared hot-row accumulators (32 KB)
constexpr int SA_PROBE   = 4;                   // linear probe depth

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

__device__ __forceinline__ void sa_atomic4(float* __restrict__ t, int lane,
                                           float v0, float v1, float v2, float v3) {
    atomicAdd(t, v0);
    atomicAdd(t + 32, v1);
    atomicAdd(t + 64, v2);
    atomicAdd(t + 96, v3);
}

// ---- 3) scatter-add ----
__global__ void scatter_add_kernel(const float* __restrict__ grad, const int* __restrict__ index,
                                   float* __restrict__ table, const int* __restrict__ counts,
                                   long long n, int hot) {
    __shared__ int   sTag[SA_SLOTS];
    __shared__ float sAcc[SA_SLOTS * SA_DIM];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    for (int k = tid; k < SA_SLOTS; k += blockDim.x) sTag[k] = -1;
    __syncthreads();

    volatile int* vt = sTag;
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
        if (c <= hot) {                                 // low contention: direct atomics
            sa_atomic4(table + (long long)r * SA_DIM + lane, lane, v0, v1, v2, v3);
            continue;
        }

        // hot row: claim an insert-only shared slot (never evicted -> adds are race free)
        const unsigned h0 = ((unsigned)r * 2654435761u) >> 7;
        int slot = -1;
        #pragma unroll
        for (int k = 0; k < SA_PROBE; ++k) {
            const int cand = (int)((h0 + (unsigned)k) & (unsigned)(SA_SLOTS - 1));
            const int t = vt[cand];
            if (t == r) { slot = cand; break; }
            if (t < 0) {
                int got = -1;
                if (lane == 0) got = atomicCAS(&sTag[cand], -1, -2);
                got = __shfl_sync(0xffffffffu, got, 0);
                if (got == -1) {                        // we own it: clear, then publish
                    float* z = sAcc + cand * SA_DIM + lane;
                    z[0] = 0.f; z[32] = 0.f; z[64] = 0.f; z[96] = 0.f;
                    __syncwarp();
                    __threadfence_block();
                    if (lane == 0) vt[cand] = r;
                    slot = cand;
                } else if (got == r) {
                    slot = cand;
                }
                break;
            }
        }
        if (slot >= 0) {
            sa_atomic4(sAcc + slot * SA_DIM + lane, lane, v0, v1, v2, v3);
        } else {
            sa_atomic4(table + (long long)r * SA_DIM + lane, lane, v0, v1, v2, v3);
        }
    }
    __syncthreads();

    // flush every resident slot once
    for (int s = warp; s < SA_SLOTS; s += SA_WARPS) {
        const int t = vt[s];
        if (t >= 0) {
            const float* a = sAcc + s * SA_DIM + lane;
            float* g = table + (long long)t * SA_DIM + lane;
            atomicAdd(g, a[0]);
            atomicAdd(g + 32, a[32]);
            atomicAdd(g + 64, a[64]);
            atomicAdd(g + 96, a[96]);
        }
    }
}

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n, int num_rows,
                               cudaStream_t stream) {
    static int* s_buf = nullptr;
    static size_t s_cap = 0;

    // replicated counters (power of two, <= 32 MiB) so the hotest counter is not serialised
    int reps = 8;
    const long long budget = 32ll << 20;
    while (reps > 1 && (long long)reps * (long long)num_rows * 4 > budget) reps >>= 1;
    if (num_rows < 1) reps = 1;
    const size_t need = (size_t)reps * (size_t)num_rows;
    if (need > s_cap) {
        if (s_buf) cudaFree(s_buf);
        cudaMalloc(&s_buf, need * sizeof(int));
        s_cap = need;
    }

    cudaMemsetAsync(table, 0, (size_t)num_rows * SA_DIM * sizeof(float), stream);
    if (n <= 0) return;

    cudaMemsetAsync(s_buf, 0, need * sizeof(int), stream);

    int cb = (int)((n + 255) / 256);
    if (cb > 4096) cb = 4096;
    sa_count_kernel<<<cb, 256, 0, stream>>>(index, s_buf, n, num_rows, reps);

    if (reps > 1) {
        int rb = (num_rows + 255) / 256;
        if (rb > 4096) rb = 4096;
        sa_fold_kernel<<<rb, 256, 0, stream>>>(s_buf, num_rows, reps);
    }

    long long nw = (n + SA_WARPS - 1) / SA_WARPS;
    int sb = (int)(nw > 640 ? 640 : nw);
    if (sb < 1) sb = 1;
    const int hot = 8 * sb;                              // ~8 hits per block to be worth sharing
    scatter_add_kernel<<<sb, SA_THREADS, 0, stream>>>(grad, index, table, s_buf, n, hot);
}
