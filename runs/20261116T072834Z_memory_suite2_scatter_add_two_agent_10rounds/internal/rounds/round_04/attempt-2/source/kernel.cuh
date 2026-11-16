// Scatter-add (embedding-bag backward) with duplicate indices.
// Round 4 vs round 2: (1) FUSED the 512 MB table clear into the scatter pass (extra
// blocks of the same launch stream zeros with __stcs float4 while the scatter blocks emit
// the bucketed (row,pos) stream), so the clear is no longer a separate DRAM round trip
// and launch; (2) removed the exposed load latency in the main kernel: each warp keeps
// 4 independent float4 grad loads in flight (unroll by 4, keys taken from shared one
// element ahead of use, tail handled explicitly). Bucketing, exact per-run atomicAdds
// and the interface are unchanged.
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
constexpr int SA_HTILE    = 4096;                     // elements per scatter tile
constexpr int SA_HTHREADS = 256;
constexpr int SA_ZB       = 1024;                     // max blocks dedicated to the fused clear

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

// pass 3: scatter (row, pos) pairs into bucket order AND clear the table in the same
// launch: blocks [0, sblocks) scatter, blocks [sblocks, gridDim.x) stream zeros.
__global__ void sa_scatter_zero_kernel(const int* __restrict__ index, long long n, int shift, int bins,
                                       int* __restrict__ cursor, int2* __restrict__ buf,
                                       float4* __restrict__ table4, long long nvec, int sblocks) {
    const int bx = (int)blockIdx.x;
    if (bx >= sblocks) {                                   // ---- fused table clear ----
        const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
        const int nb = (int)gridDim.x - sblocks;
        const long long step = (long long)nb * blockDim.x;
        for (long long i = (long long)(bx - sblocks) * blockDim.x + threadIdx.x; i < nvec; i += step)
            __stcs(table4 + i, z);
        return;
    }

    __shared__ int sh[SA_BINS];
    __shared__ int sc[SA_BINS];
    const int t  = threadIdx.x;
    const int nt = blockDim.x;
    const long long tiles = (n + SA_HTILE - 1) / SA_HTILE;
    for (long long tile = bx; tile < tiles; tile += sblocks) {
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

    // each warp reduces its own slice of the sorted tile with a 4-deep load pipeline
    const int j0    = warp * SA_CHUNK;
    const int jend  = j0 + SA_CHUNK;
    const int jsafe = jend - 1;                     // always in-range, value unused when clamped

    int cur = skey[j0];
    float4 acc = sa_row(grad, sval[j0], lane);

    int j = j0 + 1;
    float4 g0 = sa_row(grad, sval[(j + 0 < jend) ? (j + 0) : jsafe], lane);
    float4 g1 = sa_row(grad, sval[(j + 1 < jend) ? (j + 1) : jsafe], lane);
    float4 g2 = sa_row(grad, sval[(j + 2 < jend) ? (j + 2) : jsafe], lane);
    float4 g3 = sa_row(grad, sval[(j + 3 < jend) ? (j + 3) : jsafe], lane);

    for (; j + 4 <= jend; j += 4) {
        const int ks0 = skey[j], ks1 = skey[j + 1], ks2 = skey[j + 2], ks3 = skey[j + 3];
        const int p0 = (j + 4 < jend) ? (j + 4) : jsafe;
        const int p1 = (j + 5 < jend) ? (j + 5) : jsafe;
        const int p2 = (j + 6 < jend) ? (j + 6) : jsafe;
        const int p3 = (j + 7 < jend) ? (j + 7) : jsafe;
        const float4 n0 = sa_row(grad, sval[p0], lane);
        const float4 n1 = sa_row(grad, sval[p1], lane);
        const float4 n2 = sa_row(grad, sval[p2], lane);
        const float4 n3 = sa_row(grad, sval[p3], lane);

        if (ks0 == cur) { acc.x += g0.x; acc.y += g0.y; acc.z += g0.z; acc.w += g0.w; }
        else            { sa_emit(cur, acc, lane, table); cur = ks0; acc = g0; }
        if (ks1 == cur) { acc.x += g1.x; acc.y += g1.y; acc.z += g1.z; acc.w += g1.w; }
        else            { sa_emit(cur, acc, lane, table); cur = ks1; acc = g1; }
        if (ks2 == cur) { acc.x += g2.x; acc.y += g2.y; acc.z += g2.z; acc.w += g2.w; }
        else            { sa_emit(cur, acc, lane, table); cur = ks2; acc = g2; }
        if (ks3 == cur) { acc.x += g3.x; acc.y += g3.y; acc.z += g3.z; acc.w += g3.w; }
        else            { sa_emit(cur, acc, lane, table); cur = ks3; acc = g3; }

        g0 = n0; g1 = n1; g2 = n2; g3 = n3;
    }

    // drain the (at most 3) remaining elements of the slice
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        if (j + u >= jend) break;
        const float4 g = (u == 0) ? g0 : (u == 1) ? g1 : (u == 2) ? g2 : g3;
        const int k = skey[j + u];
        if (k == cur) { acc.x += g.x; acc.y += g.y; acc.z += g.z; acc.w += g.w; }
        else          { sa_emit(cur, acc, lane, table); cur = k; acc = g; }
    }
    sa_emit(cur, acc, lane, table);
}

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n, int num_rows,
                               cudaStream_t stream) {
    if (num_rows <= 0) return;
    const long long nvec = (long long)num_rows * (SA_DIM / 4);
    if (n <= 0) {
        cudaMemsetAsync(table, 0, (std::size_t)num_rows * SA_DIM * sizeof(float), stream);
        return;
    }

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

    long long hb = (n + 8191) / 8192;             if (hb > 512)  hb = 512;
    long long sb = (n + SA_HTILE - 1) / SA_HTILE; if (sb > 1024) sb = 1024;
    long long zb = (nvec + (long long)SA_HTHREADS * 32 - 1) / ((long long)SA_HTHREADS * 32);
    if (zb > SA_ZB) zb = SA_ZB;
    if (zb < 1) zb = 1;
    const long long rb = (n + SA_TILE - 1) / SA_TILE;

    sa_hist_kernel<<<(unsigned)hb, SA_HTHREADS, 0, stream>>>(index, n, shift, bins, counts);
    sa_scan_kernel<<<1, SA_BINS, 0, stream>>>(bins, counts, cursor);
    sa_scatter_zero_kernel<<<(unsigned)(sb + zb), SA_HTHREADS, 0, stream>>>(
        index, n, shift, bins, cursor, buf, reinterpret_cast<float4*>(table), nvec, (int)sb);
    scatter_add_kernel<<<(unsigned)rb, SA_THREADS, 0, stream>>>(grad, buf, table, n);

    if (async_ok) cudaFreeAsync(p, stream);
    else          cudaFree(p);
}