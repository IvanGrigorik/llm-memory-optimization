// Scatter-add with duplicate indices (embedding-bag backward).
// Measured model: time ~= 3.27 ms DRAM floor + (#global atomics)/362G, so the only lever left
// is the NUMBER of global atomics. Contributions to the hottest rows are therefore turned into
// shared-memory adds, with a much larger per-BLOCK table than a per-warp table can hold:
//  1) count pass (replicated counters) + fold + log2 histogram of the counts,
//  2) a 1-thread kernel turns the histogram into a count threshold that selects ~SA_K rows,
//  3) a collect kernel lists those hot rows,
//  4) every block loads that list into a shared hash (key -> slot) and zeroes SA_K shared
//     accumulators; because the slots are pre-assigned and never change, all concurrent shared
//     accesses are atomics (racecheck clean), no eviction or locking is needed,
//  5) rows hit once -> plain coalesced store; hot rows -> 4 shared adds; the rest -> global
//     atomics. Each block flushes its SA_K accumulators once at the end.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM     = 128;                 // fixed row width
constexpr int SA_WARPS   = 16;
constexpr int SA_THREADS = SA_WARPS * 32;
constexpr int SA_K       = 180;                 // hot rows privatised per block
constexpr int SA_HS      = 512;                 // shared hash slots (power of two)
constexpr int SA_SMEM    = SA_K * SA_DIM * (int)sizeof(float) + 2 * SA_HS * (int)sizeof(int);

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

// ---- 2) fold replicas in place and build a log2 histogram of the counts ----
__global__ void sa_fold_kernel(int* __restrict__ counts, int* __restrict__ hist, int num_rows, int reps) {
    __shared__ int sh[32];
    const int tid = threadIdx.x;
    if (tid < 32) sh[tid] = 0;
    __syncthreads();
    int i = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;
    for (; i < num_rows; i += stride) {
        int c = 0;
        #pragma unroll 4
        for (int k = 0; k < reps; ++k) c += counts[(long long)k * num_rows + i];
        counts[i] = c;
        const int b = (c <= 0) ? 0 : (32 - __clz(c));
        atomicAdd(&sh[b < 31 ? b : 31], 1);
    }
    __syncthreads();
    if (tid < 32) atomicAdd(&hist[tid], sh[tid]);
}

// ---- 3) pick a count threshold that selects about SA_K rows; reset the list counter ----
__global__ void sa_thresh_kernel(const int* __restrict__ hist, int* __restrict__ sel) {
    int cum = 0;
    int t = 2;
    for (int b = 31; b >= 1; --b) {
        const int h = hist[b];
        if (h == 0) continue;
        cum += h;
        if (cum >= SA_K) { t = 1 << (b - 1); break; }
    }
    if (t > 0x3fffffff) t = 0x3fffffff;
    sel[0] = t;                                     // threshold: keep rows with count >= t
    sel[1] = 0;                                     // collected list length
}

// ---- 4) list the rows above the threshold (capped at SA_K) ----
__global__ void sa_collect_kernel(const int* __restrict__ counts, int* __restrict__ list,
                                  int* __restrict__ sel, int num_rows) {
    const int t = sel[0];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (; i < num_rows; i += stride) {
        if (counts[i] < t) continue;
        const int pos = atomicAdd(&sel[1], 1);
        if (pos < SA_K) list[pos] = i;
    }
}

// ---- 5) zero only the rows that are not overwritten by a plain store ----
__global__ void sa_zero_kernel(float* __restrict__ table, const int* __restrict__ counts, int num_rows) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw   = blockDim.x >> 5;
    for (int r = blockIdx.x * nw + warp; r < num_rows; r += gridDim.x * nw) {
        if (counts[r] == 1) continue;
        float* t = table + (long long)r * SA_DIM + lane;
        t[0] = 0.f; t[32] = 0.f; t[64] = 0.f; t[96] = 0.f;
    }
}

// ---- 6) scatter-add ----
__global__ void scatter_add_kernel(const float* __restrict__ grad, const int* __restrict__ index,
                                   float* __restrict__ table, const int* __restrict__ counts,
                                   const int* __restrict__ hotList, const int* __restrict__ listCount,
                                   long long n) {
    extern __shared__ float smem[];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nthr = blockDim.x;

    float* sAcc = smem;
    int*   hkey = reinterpret_cast<int*>(smem + (size_t)SA_K * SA_DIM);
    int*   hpos = hkey + SA_HS;

    int hn = listCount[0];
    if (hn > SA_K) hn = SA_K;

    for (int j = threadIdx.x; j < SA_HS; j += nthr) hkey[j] = -1;
    __syncthreads();
    for (int j = threadIdx.x; j < hn; j += nthr) {           // key -> slot index
        const int r = hotList[j];
        unsigned h = (((unsigned)r * 2654435761u) >> 22) & (unsigned)(SA_HS - 1);
        for (int k = 0; k < 24; ++k) {
            const int got = atomicCAS(&hkey[h], -1, r);
            if (got == -1 || got == r) { hpos[h] = j; break; }
            h = (h + 1) & (unsigned)(SA_HS - 1);
        }
    }
    for (int j = threadIdx.x; j < SA_K * SA_DIM; j += nthr) sAcc[j] = 0.f;
    __syncthreads();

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
        int j = -1;
        unsigned h = (((unsigned)r * 2654435761u) >> 22) & (unsigned)(SA_HS - 1);
        #pragma unroll
        for (int k = 0; k < 12; ++k) {
            const int v = hkey[h];
            if (v < 0) break;
            if (v == r) { j = hpos[h]; break; }
            h = (h + 1) & (unsigned)(SA_HS - 1);
        }
        if (j >= 0) {                                   // hot row: shared accumulation
            float* a = sAcc + j * SA_DIM + lane;
            atomicAdd(a, v0); atomicAdd(a + 32, v1);
            atomicAdd(a + 64, v2); atomicAdd(a + 96, v3);
        } else {
            float* t = table + (long long)r * SA_DIM + lane;
            atomicAdd(t, v0); atomicAdd(t + 32, v1);
            atomicAdd(t + 64, v2); atomicAdd(t + 96, v3);
        }
    }
    __syncthreads();

    for (int j = warp; j < hn; j += SA_WARPS) {          // one flush per hot row
        const int r = hotList[j];
        const float* a = sAcc + j * SA_DIM + lane;
        float* t = table + (long long)r * SA_DIM + lane;
        atomicAdd(t, a[0]); atomicAdd(t + 32, a[32]);
        atomicAdd(t + 64, a[64]); atomicAdd(t + 96, a[96]);
    }
}

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n, int num_rows,
                               cudaStream_t stream) {
    static int*   s_counts = nullptr;
    static size_t s_counts_cap = 0;
    static int*   s_hist = nullptr;      // 32 bins
    static int*   s_sel = nullptr;       // [0]=threshold, [1]=list length
    static int*   s_list = nullptr;      // SA_K row ids
    static int    s_sm = 0;
    static bool   s_attr = false;

    if (s_hist == nullptr) {
        cudaMalloc(&s_hist, 32 * sizeof(int));
        cudaMalloc(&s_sel, 2 * sizeof(int));
        cudaMalloc(&s_list, (size_t)SA_K * sizeof(int));
    }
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

    if (n <= 0) {
        cudaMemsetAsync(table, 0, (size_t)num_rows * SA_DIM * sizeof(float), stream);
        return;
    }

    cudaMemsetAsync(s_counts, 0, need * sizeof(int), stream);
    cudaMemsetAsync(s_hist, 0, 32 * sizeof(int), stream);

    int cb = (int)((n + 255) / 256);
    if (cb > 4096) cb = 4096;
    sa_count_kernel<<<cb, 256, 0, stream>>>(index, s_counts, n, num_rows, reps);

    int rb = (num_rows + 255) / 256;
    if (rb > 4096) rb = 4096;
    if (rb < 1) rb = 1;
    sa_fold_kernel<<<rb, 256, 0, stream>>>(s_counts, s_hist, num_rows, reps);
    sa_thresh_kernel<<<1, 1, 0, stream>>>(s_hist, s_sel);
    sa_collect_kernel<<<rb, 256, 0, stream>>>(s_counts, s_list, s_sel, num_rows);

    int zb = (num_rows + SA_WARPS - 1) / SA_WARPS;
    if (zb > 4096) zb = 4096;
    if (zb < 1) zb = 1;
    sa_zero_kernel<<<zb, SA_THREADS, 0, stream>>>(table, s_counts, num_rows);

    long long nw = (n + SA_WARPS - 1) / SA_WARPS;
    int sb = s_sm;                                      // one block per SM (96 KB shared)
    if ((long long)sb > nw) sb = (int)nw;
    if (sb < 1) sb = 1;
    scatter_add_kernel<<<sb, SA_THREADS, SA_SMEM, stream>>>(grad, index, table, s_counts, s_list,
                                                            s_sel + 1, n);
}
