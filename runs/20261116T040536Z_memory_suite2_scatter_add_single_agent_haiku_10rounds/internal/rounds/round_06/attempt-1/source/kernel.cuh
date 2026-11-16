// Scatter-add via counting sort by destination row, then per-row gather-reduce (no atomics on table).
// Count and scatter aggregate duplicates per 1024-index tile in shared memory.
// Gather: batch of 4 grad loads per lane. Rows above 128 contributions go to the chunk pass (shorter warp tail).
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM = 128;      // row width
constexpr int SA_CH = 128;       // contributions per chunk (warp-split rows above this)
constexpr int SA_CAP = 1 << 22;  // scratch capacity for n and num_rows
constexpr int SA_SCAN_B = 1024;
constexpr int SA_HS = 2048;      // shared hash slots per tile
constexpr int SA_TILE = 1024;    // indices per tile
constexpr int SA_PROBE = 16;

__device__ int g_cnt[SA_CAP + 1];   // per-row counts; g_cnt[num_rows] = multi-row list length
__device__ int g_off[SA_CAP];       // offsets (exclusive scan, then row end after scatter)
__device__ int g_list[SA_CAP];      // rows with > SA_CH contributions
__device__ int g_loff[SA_CAP];      // chunk offsets over list
__device__ int g_perm[SA_CAP];      // grad row ids grouped by destination row
__device__ int g_bs[SA_CAP / SA_SCAN_B + 2];
__device__ int g_total;

__device__ __forceinline__ int block_incl_scan(int v, int* wsum) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int t = __shfl_up_sync(0xffffffffu, v, d);
        if (lane >= d) v += t;
    }
    if (lane == 31) wsum[w] = v;
    __syncthreads();
    if (w == 0) {
        int s = wsum[lane];
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            int t = __shfl_up_sync(0xffffffffu, s, d);
            if (lane >= d) s += t;
        }
        wsum[lane] = s;
    }
    __syncthreads();
    return v + (w ? wsum[w - 1] : 0);
}

// Adds grad rows for the m contributions whose ids are held one per lane in myi (lane l -> id l).
__device__ __forceinline__ float4 accum_ids(const float* __restrict__ grad, int myi, int m, int lane, float4 acc) {
    const unsigned FULL = 0xffffffffu;
    int j = 0;
    for (; j + 4 <= m; j += 4) {
        int id[4];
        float4 v[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) id[q] = __shfl_sync(FULL, myi, j + q);
#pragma unroll
        for (int q = 0; q < 4; ++q)
            v[q] = __ldcs(reinterpret_cast<const float4*>(grad + (size_t)id[q] * SA_DIM) + lane);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            acc.x += v[q].x; acc.y += v[q].y; acc.z += v[q].z; acc.w += v[q].w;
        }
    }
    for (; j < m; ++j) {
        int id = __shfl_sync(FULL, myi, j);
        float4 v = __ldcs(reinterpret_cast<const float4*>(grad + (size_t)id * SA_DIM) + lane);
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    return acc;
}

__device__ __forceinline__ unsigned sa_hash(int r) {
    return (static_cast<unsigned>(r) * 0x9E3779B1u) >> 21;  // 11 bits -> 2048 slots
}

// Insert row r with weight v into the shared table. Returns false if the probe limit was hit.
__device__ __forceinline__ bool sa_tab_add(int* skey, int* scnt, int r, int v) {
    unsigned h = sa_hash(r);
    for (int p = 0; p < SA_PROBE; ++p) {
        const int old = atomicCAS(&skey[h], -1, r);
        if (old == -1 || old == r) {
            atomicAdd(&scnt[h], v);
            return true;
        }
        h = (h + 1) & (SA_HS - 1);
    }
    return false;
}

// Find slot of row r in the shared table, or -1 if it overflowed.
__device__ __forceinline__ int sa_tab_find(const int* skey, int r) {
    unsigned h = sa_hash(r);
    for (int p = 0; p < SA_PROBE; ++p) {
        const int k = skey[h];
        if (k == r) return static_cast<int>(h);
        if (k == -1) return -1;
        h = (h + 1) & (SA_HS - 1);
    }
    return -1;
}

// Count duplicates per row: shared-memory aggregation per tile, one global atomic per distinct row per tile.
__global__ void __launch_bounds__(256, 6) sa_count_kernel(const int* __restrict__ index, long long n) {
    __shared__ int skey[SA_HS], scnt[SA_HS];
    const int tid = threadIdx.x;
    for (int s = tid; s < SA_HS; s += 256) { skey[s] = -1; scnt[s] = 0; }
    __syncthreads();
    const long long tb = static_cast<long long>(blockIdx.x) * SA_TILE;
#pragma unroll
    for (int k = 0; k < SA_TILE / 256; ++k) {
        const long long i = tb + k * 256 + tid;
        if (i < n) {
            const int r = index[i];
            if (!sa_tab_add(skey, scnt, r, 1)) atomicAdd(&g_cnt[r], 1);
        }
    }
    __syncthreads();
    for (int s = tid; s < SA_HS; s += 256)
        if (skey[s] >= 0) atomicAdd(&g_cnt[skey[s]], scnt[s]);
}

// Block-local scan of counts; writes block totals.
__global__ void sa_scan1_kernel(int num_rows) {
    __shared__ int wsum[32];
    const int i = blockIdx.x * SA_SCAN_B + threadIdx.x;
    const int v = (i < num_rows) ? g_cnt[i] : 0;
    const int inc = block_incl_scan(v, wsum);
    if (threadIdx.x == SA_SCAN_B - 1) g_bs[blockIdx.x] = inc;
}

// Exclusive scan of block totals (single block, loops over tiles).
__global__ void sa_scan2_kernel(int nb) {
    __shared__ int wsum[32];
    const int tid = threadIdx.x;
    int carry = 0;
    for (int base = 0; base < nb; base += SA_SCAN_B) {
        const int e = base + tid;
        const int v = (e < nb) ? g_bs[e] : 0;
        const int inc = block_incl_scan(v, wsum);
        if (e < nb) g_bs[e] = carry + inc - v;
        const int tot = wsum[31];
        __syncthreads();
        carry += tot;
    }
}

// Final exclusive offsets per row.
__global__ void sa_scan3_kernel(int num_rows) {
    __shared__ int wsum[32];
    const int i = blockIdx.x * SA_SCAN_B + threadIdx.x;
    const int v = (i < num_rows) ? g_cnt[i] : 0;
    const int inc = block_incl_scan(v, wsum);
    if (i < num_rows) g_off[i] = inc - v + g_bs[blockIdx.x];
}

// Place grad row ids into destination segments. Per tile: one global atomic per distinct row
// reserves a contiguous range; positions inside the range come from shared-memory cursors.
__global__ void __launch_bounds__(256, 6) sa_scatter_kernel(const int* __restrict__ index, long long n) {
    __shared__ int skey[SA_HS], scnt[SA_HS], sbase[SA_HS];
    const int tid = threadIdx.x;
    for (int s = tid; s < SA_HS; s += 256) { skey[s] = -1; scnt[s] = 0; }
    __syncthreads();
    const long long tb = static_cast<long long>(blockIdx.x) * SA_TILE;
    int rr[SA_TILE / 256];
#pragma unroll
    for (int k = 0; k < SA_TILE / 256; ++k) {
        const long long i = tb + k * 256 + tid;
        rr[k] = -1;
        if (i < n) {
            rr[k] = index[i];
            sa_tab_add(skey, scnt, rr[k], 1);  // overflow handled per element below
        }
    }
    __syncthreads();
    for (int s = tid; s < SA_HS; s += 256) {
        if (skey[s] >= 0) sbase[s] = atomicAdd(&g_off[skey[s]], scnt[s]);
        scnt[s] = 0;  // reused as in-tile cursor
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < SA_TILE / 256; ++k) {
        const long long i = tb + k * 256 + tid;
        if (i < n) {
            const int r = rr[k];
            const int slot = sa_tab_find(skey, r);
            int pos;
            if (slot >= 0) pos = sbase[slot] + atomicAdd(&scnt[slot], 1);
            else pos = atomicAdd(&g_off[r], 1);
            g_perm[pos] = static_cast<int>(i);
        }
    }
}

// One warp per row: gather-reduce its segment and write the row once (no atomics).
// Rows above SA_CH are zeroed here and queued for the chunked pass.
__global__ void __launch_bounds__(256, 8) scatter_add_kernel(const float* __restrict__ grad,
                                                             float* __restrict__ table, int num_rows) {
    const int r = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (r >= num_rows) return;
    float4* dst = reinterpret_cast<float4*>(table + (size_t)r * SA_DIM) + lane;
    const int c = g_cnt[r];
    if (c > SA_CH) {
        if (lane == 0) {
            const int p = atomicAdd(&g_cnt[num_rows], 1);
            g_list[p] = r;
        }
        __stcs(dst, make_float4(0.f, 0.f, 0.f, 0.f));
        return;
    }
    const int start = g_off[r] - c;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int base = 0; base < c; base += 32) {
        const int m = min(32, c - base);
        const int myi = (lane < m) ? g_perm[start + base + lane] : 0;
        acc = accum_ids(grad, myi, m, lane, acc);
    }
    __stcs(dst, acc);
}

// Chunk offsets over the multi-row list (single block).
__global__ void sa_chunks_kernel(int num_rows) {
    __shared__ int wsum[32];
    const int tid = threadIdx.x;
    const int L = g_cnt[num_rows];
    int carry = 0;
    for (int base = 0; base < L; base += SA_SCAN_B) {
        const int e = base + tid;
        int v = 0;
        if (e < L) {
            const int c = g_cnt[g_list[e]];
            v = (c + SA_CH - 1) / SA_CH;
        }
        const int inc = block_incl_scan(v, wsum);
        if (e < L) g_loff[e] = carry + inc - v;
        const int tot = wsum[31];
        __syncthreads();
        carry += tot;
    }
    if (tid == 0) g_total = carry;
}

// Chunked pass for rows above SA_CH: each block sums one chunk (8 warps x 16 contributions) and atomically adds it.
__global__ void __launch_bounds__(256) sa_multi_kernel(const float* __restrict__ grad,
                                                       float* __restrict__ table, int num_rows) {
    __shared__ __align__(16) float sh[8 * SA_DIM];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int total = g_total;
    const int L = g_cnt[num_rows];
    for (int t = blockIdx.x; t < total; t += gridDim.x) {
        int lo = 0, hi = L - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if (g_loff[mid] <= t) lo = mid; else hi = mid - 1;
        }
        const int e = lo;
        const int r = g_list[e];
        const int c = g_cnt[r];
        const int k = t - g_loff[e];
        const int cb = k * SA_CH;
        const int ce = min(cb + SA_CH, c);
        const int start = g_off[r] - c;
        const int q0 = cb + w * 16;
        const int m = max(0, min(16, ce - q0));
        const int myi = (lane < m) ? g_perm[start + q0 + lane] : 0;
        const float4 acc = accum_ids(grad, myi, m, lane, make_float4(0.f, 0.f, 0.f, 0.f));
        *reinterpret_cast<float4*>(&sh[w * SA_DIM + lane * 4]) = acc;
        __syncthreads();
        if (tid < SA_DIM) {
            float s = 0.f;
#pragma unroll
            for (int q = 0; q < 8; ++q) s += sh[q * SA_DIM + tid];
            atomicAdd(table + (size_t)r * SA_DIM + tid, s);
        }
        __syncthreads();
    }
}

// Fallback for sizes beyond the scratch capacity: direct atomics.
__global__ void scatter_add_atomic_fallback(const float* __restrict__ grad, const int* __restrict__ index,
                                            float* __restrict__ table, long long n) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n * SA_DIM) return;
    const long long row = i / SA_DIM;
    const int d = static_cast<int>(i % SA_DIM);
    atomicAdd(&table[static_cast<std::size_t>(index[row]) * SA_DIM + d], grad[i]);
}

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n, int num_rows,
                               cudaStream_t stream) {
    if (num_rows <= 0) return;
    if (n > SA_CAP || num_rows > SA_CAP) {
        cudaMemsetAsync(table, 0, static_cast<std::size_t>(num_rows) * SA_DIM * sizeof(float), stream);
        const long long threads = n * SA_DIM;
        if (threads > 0)
            scatter_add_atomic_fallback<<<static_cast<unsigned>((threads + 255) / 256), 256, 0, stream>>>(
                grad, index, table, n);
        return;
    }
    void* pcnt = nullptr;
    cudaGetSymbolAddress(&pcnt, g_cnt);
    cudaMemsetAsync(pcnt, 0, static_cast<std::size_t>(num_rows + 1) * sizeof(int), stream);
    const unsigned ntile = static_cast<unsigned>((n + SA_TILE - 1) / SA_TILE);
    if (n > 0) sa_count_kernel<<<ntile, 256, 0, stream>>>(index, n);
    const int nb = (num_rows + SA_SCAN_B - 1) / SA_SCAN_B;
    sa_scan1_kernel<<<nb, SA_SCAN_B, 0, stream>>>(num_rows);
    sa_scan2_kernel<<<1, SA_SCAN_B, 0, stream>>>(nb);
    sa_scan3_kernel<<<nb, SA_SCAN_B, 0, stream>>>(num_rows);
    if (n > 0) sa_scatter_kernel<<<ntile, 256, 0, stream>>>(index, n);
    scatter_add_kernel<<<static_cast<unsigned>((num_rows + 7) / 8), 256, 0, stream>>>(grad, table, num_rows);
    sa_chunks_kernel<<<1, SA_SCAN_B, 0, stream>>>(num_rows);
    sa_multi_kernel<<<2048, 256, 0, stream>>>(grad, table, num_rows);
}
