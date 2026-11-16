// Scatter-add (embedding-bag backward) with duplicate indices.
// Round 2 vs round 1: the per-tile run reduction now runs over a GLOBALLY bucketed
// order instead of over the raw index order, so all grad rows of a given table row
// land (almost) inside one 4096-row tile. Each row therefore needs about one global
// atomic instead of one per tile (round 1 touched hot rows once per tile), which cuts
// atomic traffic ~3x while keeping the exact same semantics.
//   pass 1 sa_hist_kernel   : per-bucket counts (row >> shift), shared histogram, one
//                             atomic flush per non-empty bucket per block
//   pass 2 sa_scan_kernel   : exclusive scan -> bucket offsets (also the scatter cursor)
//   pass 3 sa_scatter_kernel: writes (row, pos) pairs into bucket order. No cross-block
//                             atomics: each block reserves one contiguous range per
//                             bucket and hands out slots with shared atomics
//   pass 4 scatter_add_kernel (main): bitonic-sorts each 4096-element tile of the
//                             bucketed stream and emits one float4 vector of atomicAdds
//                             per equal-key run.
// Tile 4096 = 32 KB shared -> 3 blocks/SM (96 KB); grad rows are read as float4 with
// __ldcs so the streaming grad data does not evict the table lines the atomics hit.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM      = 128;                      // fixed row width
constexpr int SA_TILE     = 4096;                     // rows per sorted tile (power of two)
constexpr int SA_THREADS  = 512;
constexpr int SA_WARPS    = SA_THREADS / 32;
constexpr int SA_CHUNK    = SA_TILE / SA_WARPS;       // sorted elements scanned per warp
constexpr int SA_SENT     = 0x7fffffff;               // padding key, sorts to the end
constexpr int SA_BINS     = 1024;                     // row buckets (power of two)
constexpr int SA_HTILE    = 16384;                    // elements per bucket/scatter tile
constexpr int SA_HTHREADS = 256;

__device__ __forceinline__ float4 sa_row(const float* __restrict__ grad, int pos, int lane) {
    return __ldcs(reinterpret_cast<const float4*>(grad + (long long)pos * SA_DIM) + lane);
}

// one vector of atomics per reduced run (all lanes carry the same key)
__device__ __forceinline__ void sa_emit(int key, float4 acc, int lane, float* __restrict__ table) {
    if (key == SA_SENT) return;
    float* dst = table + (std::size_t)key * SA_DIM + 4 * lane;
    atomicAdd(dst + 0, acc.x);
    atomicAdd(dst + 1, acc.y);
    atomicAdd(dst + 2, acc.z);
    atomicAdd(dst + 3, acc.w);
}

// pass 1: number of elements per row bucket
__global__ void sa_hist_kernel(const int* __restrict__ index, long long n, int shift, int bins,
                               int* __restrict__ counts) {
    __shared__ int sh[SA_BINS];
    for (int i = threadIdx.x; i < SA_BINS; i += blockDim.x) sh[i] = 0;
    __syncthreads();
    const long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        atomicAdd(&sh[index[i] >> shift], 1);
    __syncthreads();
    for (int i = threadIdx.x; i < bins; i += blockDim.x)
        if (sh[i]) atomicAdd(&counts[i], sh[i]);
}

// pass 2: exclusive scan of the bucket counts -> offsets / scatter cursors
__global__ void sa_scan_kernel(int bins, int* __restrict__ counts, int* __restrict__ cursor) {
    __shared__ int sh[SA_BINS];
    __shared__ int own[SA_BINS];
    const int t = threadIdx.x;
    const int c = (t < bins) ? counts[t] : 0;
    sh[t] = c;
    own[t] = c;
    __syncthreads();
    for (int off = 1; off < SA_BINS; off <<= 1) {
        const int v = (t >= off) ? sh[t - off] : 0;
        __syncthreads();
        sh[t] += v;
        __syncthreads();
    }
    if (t < bins) { const int ex = sh[t] - own[t]; counts[t] = ex; cursor[t] = ex; }
}

// pass 3: scatter (row, pos) pairs into bucket order
__global__ void sa_scatter_kernel(const int* __restrict__ index, long long n, int shift, int bins,
                                  int* __restrict__ cursor, int2* __restrict__ buf) {
    __shared__ int sh[SA_BINS];
    __shared__ int sc[SA_BINS];
    const int t = threadIdx.x;
    const long long tiles = (n + SA_HTILE - 1) / SA_HTILE;
    for (long long tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const long long b0 = tile * SA_HTILE;
        const long long lim = b0 + SA_HTILE;
        const long long b1 = lim < n ? lim : n;
        for (int i = t; i < SA_BINS; i += blockDim.x) sh[i] = 0;
        __syncthreads();
        for (long long i = b0 + t; i < b1; i += blockDim.x)
            atomicAdd(&sh[index[i] >> shift], 1);
        __syncthreads();
        for (int i = t; i < bins; i += blockDim.x)
            if (sh[i]) sc[i] = atomicAdd(&cursor[i], sh[i]);
        __syncthreads();
        for (long long i = b0 + t; i < b1; i += blockDim.x) {
            const int r = index[i];
            const int j = atomicAdd(&sc[r >> shift], 1);
            buf[j] = make_int2(r, (int)i);
        }
        __syncthreads();
    }
}

// pass 4 (main): sort each tile of the bucketed stream and reduce equal-key runs
__global__ void __launch_bounds__(SA_THREADS, 3)
scatter_add_kernel(const float* __restrict__ grad, const int2* __restrict__ buf,
                   float* __restrict__ table, long long n) {
    __shared__ int skey[SA_TILE];
    __shared__ int sval[SA_TILE];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const long long base = (long long)blockIdx.x * SA_TILE;
    const int count = (base + SA_TILE <= n) ? SA_TILE : (int)(n - base);

    for (int i = tid; i < SA_TILE; i += SA_THREADS) {
        if (i < count) { const int2 p = buf[base + i]; skey[i] = p.x; sval[i] = p.y; }
        else           { skey[i] = SA_SENT;                          sval[i] = 0; }
    }
    __syncthreads();

    // bitonic sort of (skey, sval) by key
    for (int size = 2; size <= SA_TILE; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < SA_TILE; i += SA_THREADS) {
                const int ixj = i ^ stride;
                if (ixj > i) {
                    const bool asc = ((i & size) == 0);
                    const int a = skey[i], b = skey[ixj];
                    if ((a > b) == asc) {
                        skey[i] = b; skey[ixj] = a;
                        const int tv = sval[i]; sval[i] = sval[ixj]; sval[ixj] = tv;
                    }
                }
            }
            __syncthreads();
        }
    }

    // each warp reduces its own slice of the sorted tile
    const int j0   = warp * SA_CHUNK;
    const int jend = j0 + SA_CHUNK;

    int cur = skey[j0];
    float4 acc = sa_row(grad, sval[j0], lane);

    int j = j0 + 1;
    float4 g = sa_row(grad, sval[(j < jend) ? j : j0], lane);
    while (j < jend) {
        const int k  = skey[j];
        const int jn = j + 1;
        const float4 gn = sa_row(grad, sval[(jn < jend) ? jn : j0], lane);
        if (k == cur) {
            acc.x += g.x; acc.y += g.y; acc.z += g.z; acc.w += g.w;
        } else {
            sa_emit(cur, acc, lane, table);
            cur = k; acc = g;
        }
        g = gn;
        j = jn;
    }
    sa_emit(cur, acc, lane, table);
}

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n, int num_rows,
                               cudaStream_t stream) {
    cudaMemsetAsync(table, 0, (std::size_t)num_rows * SA_DIM * sizeof(float), stream);
    if (n <= 0 || num_rows <= 0) return;

    // bucket count: aim for ~SA_TILE elements per bucket, capped by the row count
    long long want = (n + SA_TILE - 1) / SA_TILE;
    if (want < 1) want = 1;
    if (want > SA_BINS) want = SA_BINS;
    if (want > (long long)num_rows) want = (long long)num_rows;
    int shift = 0;
    while (((long long)num_rows >> shift) > want) ++shift;
    const int bins = (int)((((long long)num_rows - 1) >> shift) + 1);

    const std::size_t bytes = (std::size_t)n * sizeof(int2) + 2 * SA_BINS * sizeof(int);
    void* p = nullptr;
    const bool async_ok = (cudaMallocAsync(&p, bytes, stream) == cudaSuccess);
    if (!async_ok) {
        cudaGetLastError();
        if (cudaMalloc(&p, bytes) != cudaSuccess) { cudaGetLastError(); return; }
    }
    int2* buf    = reinterpret_cast<int2*>(p);
    int*  counts = reinterpret_cast<int*>(buf + n);
    int*  cursor = counts + SA_BINS;
    cudaMemsetAsync(counts, 0, SA_BINS * sizeof(int), stream);

    long long hb = (n + 8191) / 8192;          if (hb > 512)  hb = 512;
    long long sb = (n + SA_HTILE - 1) / SA_HTILE; if (sb > 1024) sb = 1024;
    const long long rb = (n + SA_TILE - 1) / SA_TILE;

    sa_hist_kernel<<<(unsigned)hb, SA_HTHREADS, 0, stream>>>(index, n, shift, bins, counts);
    sa_scan_kernel<<<1, SA_BINS, 0, stream>>>(bins, counts, cursor);
    sa_scatter_kernel<<<(unsigned)sb, SA_HTHREADS, 0, stream>>>(index, n, shift, bins, cursor, buf);
    scatter_add_kernel<<<(unsigned)rb, SA_THREADS, 0, stream>>>(grad, buf, table, n);

    if (async_ok) cudaFreeAsync(p, stream);
    else          cudaFree(p);
}
