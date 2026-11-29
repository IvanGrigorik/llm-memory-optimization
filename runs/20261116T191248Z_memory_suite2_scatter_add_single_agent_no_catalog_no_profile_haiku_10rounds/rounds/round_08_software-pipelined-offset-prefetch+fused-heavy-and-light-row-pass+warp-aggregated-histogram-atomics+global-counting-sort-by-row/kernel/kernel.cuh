// Scatter-add via global counting sort (deterministic, atomic-free for normal rows).
// 1) histogram with warp-aggregated atomics (rank of each element within its row)
// 2) exclusive scan of counts  3) scatter element ids into row-grouped order
// 4) pre-pass: heavy rows are zeroed and split into items
// 5) one launch: leading blocks reduce heavy items (atomic partials), other blocks give each light row
//    one warp that sums its grad rows and stores the table row once (zeros for empty rows).
//    Light-row warps prefetch the next row's offsets so the offset load overlaps the current row's work.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM = 128;      // row width
constexpr int SA_MAXN = 4194304; // max entries supported by the sorted path
constexpr int SA_MAXR = 4194304; // max rows supported by the sorted path
constexpr int SA_HOT = 256;      // rows with more entries are split into items
constexpr int SA_ITEM = 2048;    // entries per hot item
constexpr int SA_MAXITEMS = 32768;
constexpr int SA_SCAN_C = 4096;  // elements per scan block
constexpr int SA_SCAN_G_MAX = 4096;
constexpr int SA_HOT_BLOCKS = 2048;

struct SaItem { int r, s, e; };

__device__ int g_cur[SA_MAXR];
__device__ int g_rank[SA_MAXN];
__device__ int g_perm[SA_MAXN];
__device__ int g_bsum[SA_SCAN_G_MAX];
__device__ SaItem g_items[SA_MAXITEMS];
__device__ int g_nitems;

// Fallback: one thread per grad element with atomics (any size).
__global__ void scatter_add_fallback_kernel(const float* __restrict__ grad, const int* __restrict__ index,
                                            float* __restrict__ table, long long n) {
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n * SA_DIM) return;
    const long long row = i / SA_DIM;
    const int d = static_cast<int>(i % SA_DIM);
    atomicAdd(&table[static_cast<std::size_t>(index[row]) * SA_DIM + d], grad[i]);
}

// histogram: rank[i] = position of element i among entries with the same index.
// Lanes with equal index are merged (match_any) so each warp issues one atomic per distinct index.
__global__ void sa_hist_kernel(const int* __restrict__ index, int* __restrict__ cur, int* __restrict__ rank, int n) {
    const unsigned full = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    const long long gw = (static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const long long nwarps = (static_cast<long long>(gridDim.x) * blockDim.x) >> 5;
    for (long long w0 = gw * 32; w0 < n; w0 += nwarps * 32) {
        const long long i = w0 + lane;
        const bool valid = i < n;
        const int r = valid ? index[i] : -(lane + 1);  // invalid lanes match only themselves
        const unsigned m = __match_any_sync(full, r);
        const int leader = __ffs(m) - 1;
        const int prefix = __popc(m & ((1u << lane) - 1u));
        int b = 0;
        if (lane == leader && valid) b = atomicAdd(&cur[r], __popc(m));
        b = __shfl_sync(full, b, leader);
        if (valid) rank[i] = b + prefix;
    }
}

__device__ __forceinline__ int block_excl_scan256(int v) {
    __shared__ int wtot[8];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) wtot[w] = x;
    __syncthreads();
    int wp = 0;
    for (int j = 0; j < w; ++j) wp += wtot[j];
    __syncthreads();
    return x - v + wp;
}

// exclusive scan, step 1: per-block sums
__global__ void sa_scan_sums_kernel(const int* __restrict__ cur, int num_rows, int* __restrict__ bsum) {
    __shared__ int wsum[8];
    const int t = threadIdx.x;
    const int b0 = blockIdx.x * SA_SCAN_C;
    int s = 0;
#pragma unroll
    for (int k = 0; k < SA_SCAN_C / 256; ++k) {
        const int i = b0 + k * 256 + t;
        if (i < num_rows) s += cur[i];
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if ((t & 31) == 0) wsum[t >> 5] = s;
    __syncthreads();
    if (t == 0) {
        int tot = 0;
        for (int j = 0; j < 8; ++j) tot += wsum[j];
        bsum[blockIdx.x] = tot;
    }
}

// exclusive scan, step 2: scan of block sums (G <= 4096), single block
__global__ void sa_scan_top_kernel(int* __restrict__ bsum, int G) {
    const int t = threadIdx.x;
    int v[16];
    int s = 0;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int i = t * 16 + k;
        v[k] = (i < G) ? bsum[i] : 0;
        s += v[k];
    }
    int run = block_excl_scan256(s);
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int i = t * 16 + k;
        if (i < G) bsum[i] = run;
        run += v[k];
    }
}

// exclusive scan, step 3: apply
__global__ void sa_scan_apply_kernel(int* __restrict__ cur, int num_rows, const int* __restrict__ bsum) {
    const int t = threadIdx.x;
    const int b0 = blockIdx.x * SA_SCAN_C + t * 16;
    int v[16];
    int s = 0;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int i = b0 + k;
        v[k] = (i < num_rows) ? cur[i] : 0;
        s += v[k];
    }
    int run = block_excl_scan256(s) + bsum[blockIdx.x];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int i = b0 + k;
        if (i < num_rows) cur[i] = run;
        run += v[k];
    }
}

// perm[start[index[i]] + rank[i]] = i
__global__ void sa_scatter_kernel(const int* __restrict__ index, const int* __restrict__ rank,
                                  const int* __restrict__ cur, int* __restrict__ perm, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        perm[cur[index[i]] + rank[i]] = i;
}

// Pre-pass: one thread per row. Heavy rows are zeroed and turned into work items.
__global__ void __launch_bounds__(256)
sa_items_kernel(const int* __restrict__ cur, int num_rows, int n, float* __restrict__ table,
                SaItem* __restrict__ items, int* __restrict__ nitems) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= num_rows) return;
    const int start = cur[r];
    const int end = (r + 1 < num_rows) ? cur[r + 1] : n;
    const int c = end - start;
    if (c <= SA_HOT) return;
    float4* trow = reinterpret_cast<float4*>(table + static_cast<std::size_t>(r) * SA_DIM);
#pragma unroll 4
    for (int k = 0; k < SA_DIM / 4; ++k) trow[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    const int nch = (c + SA_ITEM - 1) / SA_ITEM;
    const int b = atomicAdd(nitems, nch);
    for (int k = 0; k < nch; ++k) {
        SaItem it;
        it.r = r;
        it.s = start + k * SA_ITEM;
        it.e = (it.s + SA_ITEM < end) ? it.s + SA_ITEM : end;
        if (b + k < SA_MAXITEMS) items[b + k] = it;
    }
}

// Main kernel. Blocks [0, hot_blocks) reduce heavy items (warps stride over entries, partials are
// atomically added into the zeroed rows). The remaining blocks give each light row one warp.
__global__ void __launch_bounds__(256)
scatter_add_kernel(const float* __restrict__ grad, const int* __restrict__ perm, const int* __restrict__ cur,
                   float* __restrict__ table, const SaItem* __restrict__ items, const int* __restrict__ nitems,
                   int n, int num_rows, int hot_blocks) {
    __shared__ float4 sbuf[8][32];
    const int t = threadIdx.x, lane = t & 31, w = t >> 5;

    if (blockIdx.x < static_cast<unsigned>(hot_blocks)) {
        const int total = *nitems;
        for (int it = blockIdx.x; it < total; it += hot_blocks) {
            const SaItem m = items[it];
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            int p = m.s + w;
            for (; p + 24 < m.e; p += 32) {
                const int r0 = perm[p], r1 = perm[p + 8], r2 = perm[p + 16], r3 = perm[p + 24];
                const float4 v0 = reinterpret_cast<const float4*>(grad + static_cast<std::size_t>(r0) * SA_DIM)[lane];
                const float4 v1 = reinterpret_cast<const float4*>(grad + static_cast<std::size_t>(r1) * SA_DIM)[lane];
                const float4 v2 = reinterpret_cast<const float4*>(grad + static_cast<std::size_t>(r2) * SA_DIM)[lane];
                const float4 v3 = reinterpret_cast<const float4*>(grad + static_cast<std::size_t>(r3) * SA_DIM)[lane];
                acc.x += (v0.x + v1.x) + (v2.x + v3.x);
                acc.y += (v0.y + v1.y) + (v2.y + v3.y);
                acc.z += (v0.z + v1.z) + (v2.z + v3.z);
                acc.w += (v0.w + v1.w) + (v2.w + v3.w);
            }
            for (; p < m.e; p += 8) {
                const int r0 = perm[p];
                const float4 v0 = reinterpret_cast<const float4*>(grad + static_cast<std::size_t>(r0) * SA_DIM)[lane];
                acc.x += v0.x; acc.y += v0.y; acc.z += v0.z; acc.w += v0.w;
            }
            sbuf[w][lane] = acc;
            __syncthreads();
            if (t < 128) {
                const float* sf = reinterpret_cast<const float*>(&sbuf[0][0]);
                float s = 0.f;
#pragma unroll
                for (int j = 0; j < 8; ++j) s += sf[j * 128 + t];
                atomicAdd(&table[static_cast<std::size_t>(m.r) * SA_DIM + t], s);
            }
            __syncthreads();
        }
        return;
    }

    const int rb = blockIdx.x - hot_blocks;
    const int nrb = gridDim.x - hot_blocks;
    const long long wglob = (static_cast<long long>(rb) * blockDim.x + t) >> 5;
    const long long nw = (static_cast<long long>(nrb) * blockDim.x) >> 5;

    // prefetch offsets of the first row of this warp
    long long rr = wglob;
    int s_cur = 0, e_cur = 0;
    if (rr < num_rows) {
        const int r0 = static_cast<int>(rr);
        s_cur = cur[r0];
        e_cur = (r0 + 1 < num_rows) ? cur[r0 + 1] : n;
    }
    for (; rr < num_rows; rr += nw) {
        // prefetch offsets of the next row before working on the current one
        int s_nx = 0, e_nx = 0;
        const long long rn = rr + nw;
        if (rn < num_rows) {
            const int rnI = static_cast<int>(rn);
            s_nx = cur[rnI];
            e_nx = (rnI + 1 < num_rows) ? cur[rnI + 1] : n;
        }
        const int r = static_cast<int>(rr);
        const int c = e_cur - s_cur;
        if (c <= SA_HOT) {  // heavy rows are handled by items
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            int p = s_cur;
            for (; p + 4 <= e_cur; p += 4) {
                const int r0 = perm[p], r1 = perm[p + 1], r2 = perm[p + 2], r3 = perm[p + 3];
                const float4 v0 = reinterpret_cast<const float4*>(grad + static_cast<std::size_t>(r0) * SA_DIM)[lane];
                const float4 v1 = reinterpret_cast<const float4*>(grad + static_cast<std::size_t>(r1) * SA_DIM)[lane];
                const float4 v2 = reinterpret_cast<const float4*>(grad + static_cast<std::size_t>(r2) * SA_DIM)[lane];
                const float4 v3 = reinterpret_cast<const float4*>(grad + static_cast<std::size_t>(r3) * SA_DIM)[lane];
                acc.x += (v0.x + v1.x) + (v2.x + v3.x);
                acc.y += (v0.y + v1.y) + (v2.y + v3.y);
                acc.z += (v0.z + v1.z) + (v2.z + v3.z);
                acc.w += (v0.w + v1.w) + (v2.w + v3.w);
            }
            for (; p < e_cur; ++p) {
                const int r0 = perm[p];
                const float4 v0 = reinterpret_cast<const float4*>(grad + static_cast<std::size_t>(r0) * SA_DIM)[lane];
                acc.x += v0.x; acc.y += v0.y; acc.z += v0.z; acc.w += v0.w;
            }
            reinterpret_cast<float4*>(table + static_cast<std::size_t>(r) * SA_DIM)[lane] = acc;
        }
        s_cur = s_nx;
        e_cur = e_nx;
    }
}

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n, int num_rows,
                               cudaStream_t stream) {
    if (n <= 0 || num_rows <= 0) {
        cudaMemsetAsync(table, 0, static_cast<std::size_t>(num_rows) * SA_DIM * sizeof(float), stream);
        return;
    }
    if (n > SA_MAXN || num_rows > SA_MAXR) {
        cudaMemsetAsync(table, 0, static_cast<std::size_t>(num_rows) * SA_DIM * sizeof(float), stream);
        const long long threads = n * SA_DIM;
        scatter_add_fallback_kernel<<<static_cast<unsigned>((threads + 255) / 256), 256, 0, stream>>>(
            grad, index, table, n);
        return;
    }
    int *cur, *rank, *perm, *bsum, *nitems;
    SaItem* items;
    cudaGetSymbolAddress(reinterpret_cast<void**>(&cur), g_cur);
    cudaGetSymbolAddress(reinterpret_cast<void**>(&rank), g_rank);
    cudaGetSymbolAddress(reinterpret_cast<void**>(&perm), g_perm);
    cudaGetSymbolAddress(reinterpret_cast<void**>(&bsum), g_bsum);
    cudaGetSymbolAddress(reinterpret_cast<void**>(&items), g_items);
    cudaGetSymbolAddress(reinterpret_cast<void**>(&nitems), g_nitems);

    const int nn = static_cast<int>(n);
    cudaMemsetAsync(cur, 0, static_cast<std::size_t>(num_rows) * sizeof(int), stream);
    cudaMemsetAsync(nitems, 0, sizeof(int), stream);

    const int hb = (nn + 255) / 256 < 16384 ? (nn + 255) / 256 : 16384;
    sa_hist_kernel<<<hb, 256, 0, stream>>>(index, cur, rank, nn);

    const int G = (num_rows + SA_SCAN_C - 1) / SA_SCAN_C;
    sa_scan_sums_kernel<<<G, 256, 0, stream>>>(cur, num_rows, bsum);
    sa_scan_top_kernel<<<1, 256, 0, stream>>>(bsum, G);
    sa_scan_apply_kernel<<<G, 256, 0, stream>>>(cur, num_rows, bsum);

    sa_scatter_kernel<<<hb, 256, 0, stream>>>(index, rank, cur, perm, nn);

    sa_items_kernel<<<(num_rows + 255) / 256, 256, 0, stream>>>(cur, num_rows, nn, table, items, nitems);

    long long rb = (static_cast<long long>(num_rows) * 32 + 255) / 256;
    if (rb > 32768) rb = 32768;
    scatter_add_kernel<<<static_cast<unsigned>(SA_HOT_BLOCKS + rb), 256, 0, stream>>>(
        grad, perm, cur, table, items, nitems, nn, num_rows, SA_HOT_BLOCKS);
}
