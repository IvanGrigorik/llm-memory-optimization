// Scatter-add (embedding-bag backward) with duplicate indices.
// Round 5 vs round 2: the table is now written EXACTLY ONCE per row, so the 512 MB table
// memset and the atomic read-modify-write of every row are gone.
//   pass 1 sa_hist_kernel    : per-bucket counts (row >> shift)
//   pass 2 sa_scan_kernel    : exclusive scan -> bucket offsets, plus the list of "large"
//                              buckets (more than SA_TILE elements)
//   pass 3 sa_scatter_kernel : (row,pos) pairs written in bucket order
//   pass 4 sa_zero_kernel    : zero only the rows of large buckets
//   pass 5 scatter_add_kernel: block b < bins OWNS rows [b<<shift,(b+1)<<shift): it reduces
//                              its whole bucket (<= SA_TILE elements) and plain-stores every
//                              row of that range (row sum, or zeros for untouched rows).
//                              Blocks >= bins are the chunks of large buckets, which
//                              atomicAdd into the pre-zeroed rows. Cross-block atomics only
//                              survive for the few rows of large buckets.
// SA_TILE 4096 keys+vals = 32 KB shared -> 3 blocks/SM (48 warps); grad rows load as float4
// with __ldcs so the 2 GiB stream does not evict the lines the atomics work on.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM      = 128;                      // fixed row width
constexpr int SA_TILE     = 4096;                     // elements per reduced tile (power of two)
constexpr int SA_THREADS  = 512;
constexpr int SA_WARPS    = SA_THREADS / 32;
constexpr int SA_CHUNK    = SA_TILE / SA_WARPS;       // sorted elements scanned per warp
constexpr int SA_SENT     = 0x7fffffff;               // padding key, sorts to the end
constexpr int SA_BINS     = 1024;                     // row buckets (power of two)
constexpr int SA_HTILE    = 16384;                    // elements per scatter tile
constexpr int SA_HTHREADS = 256;

__device__ __forceinline__ float4 sa_row(const float* __restrict__ grad, int pos, int lane) {
    return __ldcs(reinterpret_cast<const float4*>(grad + (long long)pos * SA_DIM) + lane);
}

// one plain store per owned row (no read-modify-write, no memset needed)
__device__ __forceinline__ void sa_store(int row, float4 v, int lane, float* __restrict__ table) {
    __stcs(reinterpret_cast<float4*>(table + (std::size_t)row * SA_DIM) + lane, v);
}

__device__ __forceinline__ void sa_zero(int row, int lane, float* __restrict__ table) {
    __stcs(reinterpret_cast<float4*>(table + (std::size_t)row * SA_DIM) + lane,
           make_float4(0.f, 0.f, 0.f, 0.f));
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

// pass 2: exclusive scan of the bucket counts -> offsets / scatter cursors, and the list of
// large buckets (count > SA_TILE) as (bucket, chunk) pairs
__global__ void sa_scan_kernel(int bins, int* __restrict__ counts, int* __restrict__ cursor,
                               int2* __restrict__ biglist, int* __restrict__ nbig) {
    __shared__ int sh[SA_BINS];
    __shared__ int own[SA_BINS];
    const int t = threadIdx.x;
    const int c = (t < bins) ? counts[t] : 0;
    sh[t]  = c;
    own[t] = c;
    __syncthreads();
    for (int off = 1; off < SA_BINS; off <<= 1) {
        const int v = (t >= off) ? sh[t - off] : 0;
        __syncthreads();
        sh[t] += v;
        __syncthreads();
    }
    if (t < bins) { const int ex = sh[t] - own[t]; counts[t] = ex; cursor[t] = ex; }
    __syncthreads();
    if (t == 0) {
        counts[bins] = sh[bins - 1];          // end of the last bucket
        int k = 0;
        for (int b = 0; b < bins; ++b) {
            const int cnt = own[b];
            if (cnt > SA_TILE) {
                const int nc = (cnt + SA_TILE - 1) / SA_TILE;
                for (int c2 = 0; c2 < nc; ++c2) biglist[k++] = make_int2(b, c2);
            }
        }
        *nbig = k;
    }
}

// pass 3: scatter (row, pos) pairs into bucket order
__global__ void sa_scatter_kernel(const int* __restrict__ index, long long n, int shift, int bins,
                                  int* __restrict__ cursor, int2* __restrict__ buf) {
    __shared__ int sh[SA_BINS];
    __shared__ int sc[SA_BINS];
    const int t  = threadIdx.x;
    const int nt = blockDim.x;
    const long long tiles = (n + SA_HTILE - 1) / SA_HTILE;
    for (long long tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        const long long b0 = tile * SA_HTILE;
        const int cnt = (int)((b0 + SA_HTILE <= n) ? SA_HTILE : (n - b0));
        for (int i = t; i < SA_BINS; i += nt) sh[i] = 0;
        __syncthreads();
        for (int i = t; i < cnt; i += nt) atomicAdd(&sh[index[b0 + i] >> shift], 1);
        __syncthreads();
        for (int i = t; i < bins; i += nt)
            if (sh[i]) sc[i] = atomicAdd(&cursor[i], sh[i]);
        __syncthreads();
        for (int i = t; i < cnt; i += nt) {
            const int r = index[b0 + i];
            const int j = atomicAdd(&sc[r >> shift], 1);
            buf[j] = make_int2(r, (int)(b0 + i));
        }
        __syncthreads();
    }
}

// pass 4: zero the rows of the large buckets (they are updated with atomics)
__global__ void sa_zero_kernel(const int* __restrict__ off, float* __restrict__ table,
                               int shift, int num_rows) {
    const int b   = blockIdx.x;
    const int cnt = off[b + 1] - off[b];
    if (cnt <= SA_TILE) return;
    int lo = b << shift;
    int hi = (b + 1) << shift;
    if (hi > num_rows) hi = num_rows;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw   = blockDim.x >> 5;
    for (int rr = lo + warp; rr < hi; rr += nw) sa_zero(rr, lane, table);
}

// pass 5 (main): owner blocks write every row of their bucket exactly once; chunk blocks of
// large buckets reduce SA_TILE elements and atomicAdd into the pre-zeroed rows.
__global__ void __launch_bounds__(SA_THREADS, 3)
scatter_add_kernel(const float* __restrict__ grad, const int2* __restrict__ buf,
                   const int* __restrict__ off, const int2* __restrict__ biglist,
                   const int* __restrict__ nbig, float* __restrict__ table,
                   int shift, int bins, int num_rows) {
    __shared__ int skey[SA_TILE];
    __shared__ int sval[SA_TILE];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bx   = (int)blockIdx.x;

    long long base  = 0;
    int  count      = 0;
    int  lo = 0, hi = 0;
    bool owner = false;

    if (bx < bins) {                                   // ---- bucket owner ----
        const int b   = bx;
        const int e0  = off[b];
        const int cnt = off[b + 1] - e0;
        if (cnt > SA_TILE) return;                     // large bucket -> chunk blocks
        owner = true;
        base  = e0;
        count = cnt;
        lo = b << shift;
        hi = (b + 1) << shift;
        if (hi > num_rows) hi = num_rows;
    } else {                                           // ---- chunk of a large bucket ----
        const int j = bx - bins;
        if (j >= *nbig) return;
        const int2 w  = biglist[j];
        const int  e0 = off[w.x];
        const int  e1 = off[w.x + 1];
        const long long s = (long long)e0 + (long long)w.y * SA_TILE;
        long long e = s + SA_TILE;
        if (e > (long long)e1) e = e1;
        if (e <= s) return;
        base  = s;
        count = (int)(e - s);
    }

    if (count == 0) {                                  // empty bucket: just zero its rows
        if (owner)
            for (int rr = lo + warp; rr < hi; rr += SA_WARPS) sa_zero(rr, lane, table);
        return;
    }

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

    // Each warp emits the runs that START inside its slice (a run straddling a slice
    // boundary is finished by the warp that started it), so every row is emitted once.
    const int j0   = warp * SA_CHUNK;
    const int jlim = (j0 + SA_CHUNK < count) ? (j0 + SA_CHUNK) : count;

    int j = j0;
    while (j < jlim && j > 0 && skey[j] == skey[j - 1]) ++j;   // skip earlier warp's run tail
    int prev = (j == 0) ? (lo - 1) : skey[j - 1];
    bool last = false;

    while (j < jlim) {
        const int r = skey[j];
        float4 acc = sa_row(grad, sval[j], lane);
        int k = j + 1;
        while (k < count && skey[k] == r) {
            const float4 g = sa_row(grad, sval[k], lane);
            acc.x += g.x; acc.y += g.y; acc.z += g.z; acc.w += g.w;
            ++k;
        }
        if (owner) {
            for (int rr = prev + 1; rr < r; ++rr) sa_zero(rr, lane, table);   // untouched rows
            sa_store(r, acc, lane, table);
        } else {
            sa_emit(r, acc, lane, table);
        }
        prev = r;
        if (k >= count) last = true;
        j = k;
    }

    if (owner && last)                                 // trailing rows of the bucket
        for (int rr = prev + 1; rr < hi; ++rr) sa_zero(rr, lane, table);
}

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n,
                               int num_rows, cudaStream_t stream) {
    if (num_rows <= 0) return;
    if (n <= 0) {
        cudaMemsetAsync(table, 0, (std::size_t)num_rows * SA_DIM * sizeof(float), stream);
        return;
    }

    // row buckets: at most SA_BINS ranges of (1 << shift) rows each
    int shift = 0;
    while (((long long)SA_BINS << shift) < (long long)num_rows) ++shift;
    const int bins = (int)((((long long)num_rows - 1) >> shift) + 1);

    const long long ntile   = (n + SA_TILE - 1) / SA_TILE;
    const long long nbigmax = 2 * ntile + 4;           // >= sum of ceil(cnt/SA_TILE) over big buckets

    const std::size_t bytes = (std::size_t)n * sizeof(int2)
                            + (std::size_t)(2 * SA_BINS + 2) * sizeof(int)
                            + (std::size_t)nbigmax * sizeof(int2)
                            + sizeof(int);
    void* p = nullptr;
    const bool async_ok = (cudaMallocAsync(&p, bytes, stream) == cudaSuccess);
    if (!async_ok) {
        cudaGetLastError();
        if (cudaMalloc(&p, bytes) != cudaSuccess) { cudaGetLastError(); return; }
    }
    int2* buf     = reinterpret_cast<int2*>(p);
    int*  counts  = reinterpret_cast<int*>(buf + n);
    int*  cursor  = counts + (SA_BINS + 2);
    int2* biglist = reinterpret_cast<int2*>(cursor + SA_BINS);
    int*  nbig    = reinterpret_cast<int*>(biglist + nbigmax);
    cudaMemsetAsync(counts, 0, (2 * SA_BINS + 2) * sizeof(int), stream);

    long long hb = (n + 8191) / 8192;              if (hb > 512)  hb = 512;
    long long sb = (n + SA_HTILE - 1) / SA_HTILE;  if (sb > 1024) sb = 1024;
    const long long rb = (long long)bins + nbigmax;

    sa_hist_kernel<<<(unsigned)hb, SA_HTHREADS, 0, stream>>>(index, n, shift, bins, counts);
    sa_scan_kernel<<<1, SA_BINS, 0, stream>>>(bins, counts, cursor, biglist, nbig);
    sa_scatter_kernel<<<(unsigned)sb, SA_HTHREADS, 0, stream>>>(index, n, shift, bins, cursor, buf);
    sa_zero_kernel<<<(unsigned)bins, SA_HTHREADS, 0, stream>>>(counts, table, shift, num_rows);
    scatter_add_kernel<<<(unsigned)rb, SA_THREADS, 0, stream>>>(
        grad, buf, counts, biglist, nbig, table, shift, bins, num_rows);

    if (async_ok) cudaFreeAsync(p, stream);
    else          cudaFree(p);
}
