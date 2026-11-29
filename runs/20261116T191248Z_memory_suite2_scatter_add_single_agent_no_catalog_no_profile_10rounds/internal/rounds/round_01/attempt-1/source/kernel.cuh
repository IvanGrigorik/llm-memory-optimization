// Scatter-add with duplicate indices (embedding-bag backward).
// Changes vs baseline:
//  1) a counting pass classifies every table row (replicated counters spread the hot-counter
//     atomics, then folded in place),
//  2) rows hit exactly once are written with plain float4 stores (no read-modify-write),
//  3) the hotest rows are accumulated in per-block shared memory (4-way assocative, "hotest
//     wins" eviction) and flushed once per block, which removes the serialised global
//     atomics on the very hot rows.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM     = 128;                 // fixed row width
constexpr int SA_WARPS   = 8;                   // warps per block
constexpr int SA_THREADS = SA_WARPS * 32;
constexpr int SA_SETS    = 16;                  // hash sets per block
constexpr int SA_WAYS    = 4;                   // ways per set
constexpr int SA_SLOTS   = SA_SETS * SA_WAYS;   // 64 shared slots = 32 KB
constexpr int SA_HOT     = 16;                  // rows hit more often compete for a slot

__device__ inline void sa_add4(float* __restrict__ base, const float4 v) {
    atomicAdd(base + 0, v.x);
    atomicAdd(base + 1, v.y);
    atomicAdd(base + 2, v.z);
    atomicAdd(base + 3, v.w);
}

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

// ---- 2) fold the replicas into the first one (in place, one thread per row) ----
__global__ void sa_fold_kernel(int* __restrict__ counts, int num_rows, int reps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_rows) return;
    int c = 0;
    #pragma unroll 4
    for (int k = 0; k < reps; ++k) c += counts[(long long)k * num_rows + i];
    counts[i] = c;
}

// ---- 3) scatter-add ----
__global__ void scatter_add_kernel(const float4* __restrict__ grad, const int* __restrict__ index,
                                   float4* __restrict__ table, const int* __restrict__ counts,
                                   long long n, int num_rows) {
    __shared__ int   sTag[SA_SLOTS];
    __shared__ int   sLock[SA_SETS];
    __shared__ float sAcc[SA_SLOTS * SA_DIM];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    volatile int* vt = sTag;
    volatile int* vl = sLock;

    if (tid < SA_SLOTS) sTag[tid] = -1;
    if (tid < SA_SETS)  sLock[tid] = 0;
    __syncthreads();

    float* tab = reinterpret_cast<float*>(table);
    const long long totW = (long long)gridDim.x * SA_WARPS;
    long long i = (long long)blockIdx.x * SA_WARPS + warp;

    for (; i < n; i += totW) {
        const int r = __ldg(&index[i]);
        const int c = __ldg(&counts[r]);
        const float4 v = __ldg(&grad[i * 32 + lane]);

        if (c == 1) {                                   // single contributor: plain store
            table[(long long)r * 32 + lane] = v;
            continue;
        }
        if (c <= SA_HOT) {                              // low contention: direct atomics
            sa_add4(tab + (long long)r * SA_DIM + 4 * lane, v);
            continue;
        }

        // hot row: privatise it in this block's shared accumulator table
        const int set = (int)(((unsigned)r * 2654435761u) >> 10) & (SA_SETS - 1);
        if (lane == 0) {
            while (atomicExch(&sLock[set], 1) != 0) { }
        }
        __syncwarp();
        __threadfence_block();

        int way = -1;
        #pragma unroll
        for (int k = 0; k < SA_WAYS; ++k) {
            if (vt[set * SA_WAYS + k] == r) { way = k; break; }
        }
        if (way < 0) {
            #pragma unroll
            for (int k = 0; k < SA_WAYS; ++k) {
                if (vt[set * SA_WAYS + k] < 0) { way = k; break; }
            }
        }
        if (way < 0) {                                  // set full: keep the hotest rows
            int minc = 0x7fffffff;
            int vict = 0;
            #pragma unroll
            for (int k = 0; k < SA_WAYS; ++k) {
                const int cc = __ldg(&counts[vt[set * SA_WAYS + k]]);
                if (cc < minc) { minc = cc; vict = k; }
            }
            if (c > minc) way = vict;
        }
        if (way >= 0) {
            const int slot = set * SA_WAYS + way;
            if (vt[slot] != r) {                        // claim or evict
                const int t = vt[slot];
                if (t >= 0) {
                    float* g = tab + (long long)t * SA_DIM + 4 * lane;
                    const float4 o = *reinterpret_cast<const float4*>(&sAcc[slot * SA_DIM + 4 * lane]);
                    atomicAdd(g + 0, o.x); atomicAdd(g + 1, o.y);
                    atomicAdd(g + 2, o.z); atomicAdd(g + 3, o.w);
                }
                *reinterpret_cast<float4*>(&sAcc[slot * SA_DIM + 4 * lane]) =
                    make_float4(0.f, 0.f, 0.f, 0.f);
                vl[slot] = r;
            }
            float4 a = *reinterpret_cast<float4*>(&sAcc[slot * SA_DIM + 4 * lane]);
            a.x += v.x; a.y += v.y; a.z += v.z; a.w += v.w;
            *reinterpret_cast<float4*>(&sAcc[slot * SA_DIM + 4 * lane]) = a;
        }
        __threadfence_block();
        __syncwarp();
        if (lane == 0) vl[set] = 0;
        if (way < 0) sa_add4(tab + (long long)r * SA_DIM + 4 * lane, v);
    }
    __syncthreads();

    // flush every still resident slot once
    for (int s = warp; s < SA_SLOTS; s += SA_WARPS) {
        const int t = vt[s];
        if (t >= 0) {
            float* g = tab + (long long)t * SA_DIM + 4 * lane;
            const float4 o = *reinterpret_cast<const float4*>(&sAcc[s * SA_DIM + 4 * lane]);
            atomicAdd(g + 0, o.x); atomicAdd(g + 1, o.y);
            atomicAdd(g + 2, o.z); atomicAdd(g + 3, o.w);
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
    scatter_add_kernel<<<sb, SA_THREADS, 0, stream>>>(
        reinterpret_cast<const float4*>(grad), index, reinterpret_cast<float4*>(table), s_buf, n, num_rows);
}
