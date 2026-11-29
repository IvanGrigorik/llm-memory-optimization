// Scatter-add with duplicate indices (embedding-bag backward).
// Design (no shared memory at all, so no shared-memory races):
//  1) counting pass (replicated counters, folded in place) -> every row knows its hit count,
//  2) rows hit once are written with plain coalesced stores (no read-modify-write),
//  3) rows hit more than `hot` times are staged in a small L2-resident global buffer
//     (2048 slots x 8 block replicas x 128 floats) claimed by tag CAS, which removes the
//     serialised atomics on the very hot rows; a final tiny kernel folds the replicas in.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM     = 128;                 // fixed row width
constexpr int SA_WARPS   = 8;
constexpr int SA_THREADS = SA_WARPS * 32;
constexpr int SA_STAGE_H = 2048;                // staged hot rows
constexpr int SA_STAGE_R = 8;                   // replicas (one per block stripe)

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
                                   float* __restrict__ stage, int* __restrict__ stageTags,
                                   long long n, int hot) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int rep  = blockIdx.x & (SA_STAGE_R - 1);
    volatile int* vtags = stageTags;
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
        if (c > hot) {                                  // hot row: privatised staging slot
            const int slot = (int)((((unsigned)r * 2654435761u) >> 9) & (unsigned)(SA_STAGE_H - 1));
            int t = vtags[slot];
            if (t != r && t < 0) {
                int got = 0;
                if (lane == 0) got = atomicCAS(&stageTags[slot], -1, r);
                got = __shfl_sync(0xffffffffu, got, 0);
                if (got == -1 || got == r) t = r;
            }
            if (t == r) {
                float* s = stage + ((long long)rep * SA_STAGE_H + slot) * SA_DIM + lane;
                atomicAdd(s, v0); atomicAdd(s + 32, v1);
                atomicAdd(s + 64, v2); atomicAdd(s + 96, v3);
                continue;
            }
        }
        float* t = table + (long long)r * SA_DIM + lane;
        atomicAdd(t, v0); atomicAdd(t + 32, v1);
        atomicAdd(t + 64, v2); atomicAdd(t + 96, v3);
    }
}

// ---- 4) fold the staging replicas into the table ----
__global__ void sa_merge_kernel(float* __restrict__ table, const int* __restrict__ stageTags,
                                const float* __restrict__ stage) {
    const int slot = blockIdx.x;
    const int t = stageTags[slot];
    if (t < 0) return;
    const int d = threadIdx.x;                          // 0..SA_DIM-1
    float s = 0.f;
    #pragma unroll
    for (int r = 0; r < SA_STAGE_R; ++r)
        s += stage[((long long)r * SA_STAGE_H + slot) * SA_DIM + d];
    atomicAdd(&table[(long long)t * SA_DIM + d], s);
}

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n, int num_rows,
                               cudaStream_t stream) {
    static int*   s_counts = nullptr;
    static size_t s_counts_cap = 0;
    static int*   s_tags = nullptr;
    static float* s_stage = nullptr;

    if (s_tags == nullptr) {
        cudaMalloc(&s_tags, (size_t)SA_STAGE_H * sizeof(int));
        cudaMalloc(&s_stage, (size_t)SA_STAGE_R * SA_STAGE_H * SA_DIM * sizeof(float));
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
    cudaMemsetAsync(s_tags, 0xFF, (size_t)SA_STAGE_H * sizeof(int), stream);
    cudaMemsetAsync(s_stage, 0, (size_t)SA_STAGE_R * SA_STAGE_H * SA_DIM * sizeof(float), stream);

    int cb = (int)((n + 255) / 256);
    if (cb > 4096) cb = 4096;
    sa_count_kernel<<<cb, 256, 0, stream>>>(index, s_counts, n, num_rows, reps);

    if (reps > 1) {
        int rb = (num_rows + 255) / 256;
        if (rb > 4096) rb = 4096;
        sa_fold_kernel<<<rb, 256, 0, stream>>>(s_counts, num_rows, reps);
    }

    long long nw = (n + SA_WARPS - 1) / SA_WARPS;
    int sb = (int)(nw > 640 ? 640 : nw);
    if (sb < 1) sb = 1;
    long long hot = n / (4ll * SA_STAGE_H);             // ~SA_STAGE_H rows qualify
    if (hot < 8) hot = 8;
    if (hot > 0x3fffffff) hot = 0x3fffffff;

    scatter_add_kernel<<<sb, SA_THREADS, 0, stream>>>(grad, index, table, s_counts, s_stage, s_tags, n,
                                                      (int)hot);
    sa_merge_kernel<<<SA_STAGE_H, SA_DIM, 0, stream>>>(table, s_tags, s_stage);
}
