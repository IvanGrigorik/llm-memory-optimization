// Scatter-add with duplicate indices (embedding-bag backward).
// Round 8's structure (the fastest so far) with two isolated refinements:
//  - counter replicas 8 -> 4: halves the counts-array zero + fold traffic; warp-aggregated
//    counting keeps the hottest counter cheap,
//  - a cheap "c < threshold" pre-filter skips the shared hash probe for rows that cannot be in
//    the hot list (about 35% of all rows), saving shared lookups on the critical path.
// Structure: top ~112 rows by count accumulate in a pre-seeded per-block shared table (all
// concurrent shared accesses are atomics, slots never change), rows hit once get plain
// coalesced __stcs stores, the rest use global atomics, only rows not written by a plain store
// are pre-zeroed, grad is read with __ldcs, two rows in flight, 2 blocks/SM (32 warps).
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM     = 128;
constexpr int SA_WARPS   = 16;
constexpr int SA_THREADS = SA_WARPS * 32;
constexpr int SA_K       = 112;
constexpr int SA_HS      = 512;
constexpr int SA_NB      = 64;
constexpr int SA_SMEM    = SA_K * SA_DIM * (int)sizeof(float) + 2 * SA_HS * (int)sizeof(int);

// ---- 1) count how many grad rows hit each table row (warp aggregated) ----
__global__ void sa_count_kernel(const int* __restrict__ index, int* __restrict__ counts,
                                long long n, int num_rows, int reps) {
    const int lane = threadIdx.x & 31;
    const int rmask = reps - 1;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long stride = (long long)gridDim.x * blockDim.x;
    if (i >= n) return;
    const int iters = (int)((n - i + stride - 1) / stride);
    const int imax  = __reduce_max_sync(0xffffffffu, iters);
    for (int k = 0; k < imax; ++k) {
        const long long idx = i + (long long)k * stride;
        const int r = (idx < n) ? __ldg(&index[idx]) : -1;
        const unsigned m = __match_any_sync(0xffffffffu, r);
        const int leader = __ffs((int)m) - 1;
        if (lane == leader && r >= 0) {
            int* c = counts + (long long)((int)idx & rmask) * num_rows;
            atomicAdd(&c[r], __popc(m));
        }
    }
}

// ---- 2) fold replicas in place and build a fine log histogram of the counts ----
__global__ void sa_fold_kernel(int* __restrict__ counts, int* __restrict__ hist, int num_rows, int reps) {
    __shared__ int sh[SA_NB];
    const int tid = threadIdx.x;
    if (tid < SA_NB) sh[tid] = 0;
    __syncthreads();
    int i = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;
    for (; i < num_rows; i += stride) {
        int c = 0;
        #pragma unroll 4
        for (int k = 0; k < reps; ++k) c += counts[(long long)k * num_rows + i];
        counts[i] = c;
        int b = (c <= 1) ? 0 : (int)(__logf((float)c) * 4.0f);
        if (b > SA_NB - 1) b = SA_NB - 1;
        atomicAdd(&sh[b], 1);
    }
    __syncthreads();
    if (tid < SA_NB) atomicAdd(&hist[tid], sh[tid]);
}

// ---- 3) threshold keeping at most SA_K rows above it ----
__global__ void sa_thresh_kernel(const int* __restrict__ hist, int* __restrict__ sel) {
    int cum = 0;
    int t = 2;
    for (int b = SA_NB - 1; b >= 1; --b) {
        if (hist[b] == 0) continue;
        cum += hist[b];
        if (cum >= SA_K) { t = (int)__expf((float)(b + 1) * 0.25f); break; }
    }
    if (t < 2) t = 2;
    if (t > 0x3fffffff) t = 0x3fffffff;
    sel[0] = t;
    sel[1] = 0;
}

// ---- 4) collect the hot rows and pre-zero every row not written by a plain store ----
__global__ void sa_prep_kernel(float* __restrict__ table, const int* __restrict__ counts,
                               int* __restrict__ list, int* __restrict__ sel, int num_rows) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw   = blockDim.x >> 5;
    const int t    = sel[0];
    for (int r = blockIdx.x * nw + warp; r < num_rows; r += gridDim.x * nw) {
        const int c = counts[r];
        if (c >= t && lane == 0) {
            const int pos = atomicAdd(&sel[1], 1);
            if (pos < SA_K) list[pos] = r;
        }
        if (c != 1) {
            float* p = table + (long long)r * SA_DIM + lane;
            __stcs(p, 0.f); __stcs(p + 32, 0.f); __stcs(p + 64, 0.f); __stcs(p + 96, 0.f);
        }
    }
}

// ---- 5) apply one grad row ----
__device__ __forceinline__ void sa_apply(const int r, const int c, const int thr,
                                         const float v0, const float v1,
                                         const float v2, const float v3, const int lane,
                                         float* __restrict__ table, float* __restrict__ sAcc,
                                         const int* __restrict__ hkey, const int* __restrict__ hpos) {
    if (c == 1) {                                       // single contributor: plain store
        float* t = table + (long long)r * SA_DIM + lane;
        __stcs(t, v0); __stcs(t + 32, v1); __stcs(t + 64, v2); __stcs(t + 96, v3);
        return;
    }
    if (c >= thr) {                                     // possible hot row: shared lookup
        int j = -1;
        unsigned h = (((unsigned)r * 2654435761u) >> 22) & (unsigned)(SA_HS - 1);
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int v = hkey[h];
            if (v < 0) break;
            if (v == r) { j = hpos[h]; break; }
            h = (h + 1) & (unsigned)(SA_HS - 1);
        }
        if (j >= 0) {                                   // hot row: shared accumulation
            float* a = sAcc + j * SA_DIM + lane;
            atomicAdd(a, v0); atomicAdd(a + 32, v1);
            atomicAdd(a + 64, v2); atomicAdd(a + 96, v3);
            return;
        }
    }
    float* t = table + (long long)r * SA_DIM + lane;
    atomicAdd(t, v0); atomicAdd(t + 32, v1);
    atomicAdd(t + 64, v2); atomicAdd(t + 96, v3);
}

// ---- 6) scatter-add ----
__global__ void __launch_bounds__(SA_THREADS, 2) scatter_add_kernel(
        const float* __restrict__ grad, const int* __restrict__ index,
        float* __restrict__ table, const int* __restrict__ counts,
        const int* __restrict__ hotList, const int* __restrict__ sel, long long n) {
    extern __shared__ float smem[];
    const int lane  = threadIdx.x & 31;
    const int warp  = threadIdx.x >> 5;
    const int nthr  = blockDim.x;
    const int nwarp = nthr >> 5;

    float* sAcc = smem;
    int*   hkey = reinterpret_cast<int*>(smem + (size_t)SA_K * SA_DIM);
    int*   hpos = hkey + SA_HS;

    const int thr = sel[0];
    int hn = sel[1];
    if (hn > SA_K) hn = SA_K;

    for (int j = threadIdx.x; j < SA_HS; j += nthr) hkey[j] = -1;
    __syncthreads();
    for (int j = threadIdx.x; j < hn; j += nthr) {       // key -> slot index
        const int r = hotList[j];
        unsigned h = (((unsigned)r * 2654435761u) >> 22) & (unsigned)(SA_HS - 1);
        for (int k = 0; k < 32; ++k) {
            const int got = atomicCAS(&hkey[h], -1, r);
            if (got == -1 || got == r) { hpos[h] = j; break; }
            h = (h + 1) & (unsigned)(SA_HS - 1);
        }
    }
    for (int j = threadIdx.x; j < SA_K * SA_DIM; j += nthr) sAcc[j] = 0.f;
    __syncthreads();

    const long long totW = (long long)gridDim.x * nwarp;
    long long i = (long long)blockIdx.x * nwarp + warp;
    for (; i + totW < n; i += 2 * totW) {                // two rows in flight
        const int rA = __ldg(&index[i]);
        const int rB = __ldg(&index[i + totW]);
        const float* gA = grad + i * SA_DIM + lane;
        const float* gB = grad + (i + totW) * SA_DIM + lane;
        const float a0 = __ldcs(gA),      a1 = __ldcs(gA + 32);
        const float a2 = __ldcs(gA + 64), a3 = __ldcs(gA + 96);
        const float b0 = __ldcs(gB),      b1 = __ldcs(gB + 32);
        const float b2 = __ldcs(gB + 64), b3 = __ldcs(gB + 96);
        const int cA = __ldg(&counts[rA]);
        const int cB = __ldg(&counts[rB]);
        sa_apply(rA, cA, thr, a0, a1, a2, a3, lane, table, sAcc, hkey, hpos);
        sa_apply(rB, cB, thr, b0, b1, b2, b3, lane, table, sAcc, hkey, hpos);
    }
    for (; i < n; i += totW) {
        const int r = __ldg(&index[i]);
        const int c = __ldg(&counts[r]);
        const float* g = grad + i * SA_DIM + lane;
        const float v0 = __ldcs(g),      v1 = __ldcs(g + 32);
        const float v2 = __ldcs(g + 64), v3 = __ldcs(g + 96);
        sa_apply(r, c, thr, v0, v1, v2, v3, lane, table, sAcc, hkey, hpos);
    }
    __syncthreads();

    for (int j = warp; j < hn; j += nwarp) {             // one flush per hot row
        const int r = hotList[j];
        const float* a = sAcc + j * SA_DIM + lane;
        float* t = table + (long long)r * SA_DIM + lane;
        atomicAdd(t, a[0]); atomicAdd(t + 32, a[32]);
        atomicAdd(t + 64, a[64]); atomicAdd(t + 96, a[96]);
    }
}

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n,
                               int num_rows, cudaStream_t stream) {
    static int*   s_counts = nullptr;
    static size_t s_counts_cap = 0;
    static int*   s_hist = nullptr;
    static int*   s_sel = nullptr;
    static int*   s_list = nullptr;
    static int    s_sm = 0;
    static bool   s_attr = false;

    if (s_hist == nullptr) {
        cudaMalloc(&s_hist, SA_NB * sizeof(int));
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
    int reps = 4;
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
    cudaMemsetAsync(s_hist, 0, SA_NB * sizeof(int), stream);

    int cb = (int)((n + 255) / 256);
    if (cb > 4096) cb = 4096;
    sa_count_kernel<<<cb, 256, 0, stream>>>(index, s_counts, n, num_rows, reps);

    int rb = (num_rows + 255) / 256;
    if (rb > 4096) rb = 4096;
    if (rb < 1) rb = 1;
    sa_fold_kernel<<<rb, 256, 0, stream>>>(s_counts, s_hist, num_rows, reps);
    sa_thresh_kernel<<<1, 1, 0, stream>>>(s_hist, s_sel);

    int zb = (num_rows + SA_WARPS - 1) / SA_WARPS;
    if (zb > 4096) zb = 4096;
    if (zb < 1) zb = 1;
    sa_prep_kernel<<<zb, SA_THREADS, 0, stream>>>(table, s_counts, s_list, s_sel, num_rows);

    long long nw = (n + SA_WARPS - 1) / SA_WARPS;
    int sb = 2 * s_sm;                                   // two blocks per SM
    if ((long long)sb > nw) sb = (int)nw;
    if (sb < 1) sb = 1;
    scatter_add_kernel<<<sb, SA_THREADS, SA_SMEM, stream>>>(grad, index, table, s_counts, s_list,
                                                            s_sel, n);
}
