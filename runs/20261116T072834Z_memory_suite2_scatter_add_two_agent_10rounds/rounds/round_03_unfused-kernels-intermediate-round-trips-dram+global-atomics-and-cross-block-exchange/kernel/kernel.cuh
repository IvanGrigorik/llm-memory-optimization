// Scatter-add (embedding-bag backward) with duplicate indices.
// Round 3 vs round 2: the 512 MB table clear is FUSED into the scatter pass (extra
// blocks of the same kernel stream zeros with __stcs float4 while the scatter blocks
// write the bucketed (row,pos) stream), so the clear no longer needs its own DRAM
// pass or launch and overlaps the scatter; and the per-tile sort now carries one
// packed 64-bit (row<<32|pos) key in a single 4096-entry shared array instead of
// key+val pairs, roughly halving the shared instructions of the bitonic sort at the
// same 32 KB (still 3 blocks/SM, 48 warps/SM). The main kernel still emits one
// 4-lane atomicAdd vector per equal-row run.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM      = 128;
constexpr int SA_TILE     = 4096;
constexpr int SA_THREADS  = 512;
constexpr int SA_WARPS    = SA_THREADS / 32;
constexpr int SA_CHUNK    = SA_TILE / SA_WARPS;
constexpr int SA_BINS     = 1024;
constexpr int SA_HTILE    = 4096;
constexpr int SA_HTHREADS = 256;
constexpr unsigned long long SA_SENT64 = ~0ULL;

__device__ __forceinline__ float4 sa_row(const float* __restrict__ grad, int pos, int lane) {
    return __ldcs(reinterpret_cast<const float4*>(grad + (long long)pos * SA_DIM) + lane);
}

__device__ __forceinline__ int sa_pos(unsigned long long v) {
    return (v == SA_SENT64) ? 0 : (int)(v & 0xffffffffu);
}

__device__ __forceinline__ void sa_emit(int key, float4 acc, int lane, float* __restrict__ table) {
    if (key < 0) return;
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
    if (t == 0) counts[bins] = sh[SA_BINS - 1];
}

// pass 3: scatter (row,pos) into bucket order AND clear the table in the same pass.
__global__ void sa_scatter_zero_kernel(const int* __restrict__ index, long long n, int shift, int bins,
                                       int* __restrict__ cursor, unsigned long long* __restrict__ buf,
                                       float4* __restrict__ table4, long long nvec, int sblocks) {
    const int bx = (int)blockIdx.x;
    if (bx >= sblocks) {                       // ---- table clear ----
        const int nb = (int)gridDim.x - sblocks;
        const int b  = bx - sblocks;
        const float4 z = make_float4(0.f, 0.f, 0.f, 0.f);
        const long long stride = (long long)nb * blockDim.x;
        for (long long i = (long long)b * blockDim.x + threadIdx.x; i < nvec; i += stride)
            __stcs(table4 + i, z);
        return;
    }

    __shared__ int sh[SA_BINS];
    __shared__ int sc[SA_BINS];
    __shared__ int prow[SA_HTILE];
    const int t  = threadIdx.x;
    const int nt = blockDim.x;
    const long long tiles = (n + SA_HTILE - 1) / SA_HTILE;
    for (long long tile = bx; tile < tiles; tile += sblocks) {
        const long long b0 = tile * SA_HTILE;
        const int cnt = (int)((b0 + SA_HTILE <= n) ? SA_HTILE : (n - b0));
        for (int i = t; i < SA_BINS; i += nt) sh[i] = 0;
        __syncthreads();
        for (int i = t; i < cnt; i += nt) {
            const int r = index[b0 + i];
            prow[i] = r;
            atomicAdd(&sh[r >> shift], 1);
        }
        __syncthreads();
        for (int i = t; i < bins; i += nt)
            if (sh[i]) sc[i] = atomicAdd(&cursor[i], sh[i]);
        __syncthreads();
        for (int i = t; i < cnt; i += nt) {
            const int r = prow[i];
            const int j = atomicAdd(&sc[r >> shift], 1);
            buf[j] = ((unsigned long long)(unsigned)r << 32) | (unsigned)(int)(b0 + i);
        }
        __syncthreads();
    }
}

// pass 4 (main): sort each tile of the bucketed stream and reduce equal-key runs
__global__ void __launch_bounds__(SA_THREADS, 3)
scatter_add_kernel(const float* __restrict__ grad, const unsigned long long* __restrict__ buf,
                   float* __restrict__ table, long long n) {
    __shared__ unsigned long long sk[SA_TILE];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const long long base = (long long)blockIdx.x * SA_TILE;
    const int count = (base + SA_TILE <= n) ? SA_TILE : (int)(n - base);

    for (int i = tid; i < SA_TILE; i += SA_THREADS)
        sk[i] = (i < count) ? buf[base + i] : SA_SENT64;
    __syncthreads();

    // bitonic sort of the packed keys
    for (int size = 2; size <= SA_TILE; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < SA_TILE; i += SA_THREADS) {
                const int ixj = i ^ stride;
                if (ixj > i) {
                    const bool asc = ((i & size) == 0);
                    const unsigned long long a = sk[i], b = sk[ixj];
                    if ((a > b) == asc) { sk[i] = b; sk[ixj] = a; }
                }
            }
            __syncthreads();
        }
    }

    // each warp reduces its own slice of the sorted tile
    const int j0   = warp * SA_CHUNK;
    const int jend = j0 + SA_CHUNK;

    int cur = (int)(sk[j0] >> 32);
    float4 acc = sa_row(grad, sa_pos(sk[j0]), lane);

    int j = j0 + 1;
    float4 g = sa_row(grad, sa_pos(sk[j]), lane);
    while (j < jend) {
        const int k  = (int)(sk[j] >> 32);
        const int jn = j + 1;
        const int pn = sa_pos(sk[(jn < jend) ? jn : j]);
        const float4 gn = sa_row(grad, pn, lane);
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
    if (num_rows <= 0) return;
    const long long nvec = (long long)num_rows * (SA_DIM / 4);
    if (n <= 0) {
        cudaMemsetAsync(table, 0, (std::size_t)num_rows * SA_DIM * sizeof(float), stream);
        return;
    }

    long long want = (n + SA_TILE - 1) / SA_TILE;
    if (want < 1) want = 1;
    if (want > SA_BINS) want = SA_BINS;
    if (want > (long long)num_rows) want = (long long)num_rows;
    int shift = 0;
    while (((long long)num_rows >> shift) > want) ++shift;
    const int bins = (int)((((long long)num_rows - 1) >> shift) + 1);

    const std::size_t bytes = (std::size_t)n * sizeof(unsigned long long) + (2 * SA_BINS + 2) * sizeof(int);
    void* p = nullptr;
    const bool async_ok = (cudaMallocAsync(&p, bytes, stream) == cudaSuccess);
    if (!async_ok) {
        cudaGetLastError();
        if (cudaMalloc(&p, bytes) != cudaSuccess) { cudaGetLastError(); return; }
    }
    unsigned long long* buf = reinterpret_cast<unsigned long long*>(p);
    int* counts = reinterpret_cast<int*>(buf + n);
    int* cursor = counts + SA_BINS + 1;
    cudaMemsetAsync(counts, 0, (SA_BINS + 1) * sizeof(int), stream);

    long long hb = (n + 8191) / 8192;             if (hb > 512) hb = 512;
    long long sb = (n + SA_HTILE - 1) / SA_HTILE; if (sb > 256) sb = 256;
    long long zb = (nvec + (long long)SA_HTHREADS * 64 - 1) / ((long long)SA_HTHREADS * 64);
    if (zb > 384) zb = 384;
    const long long rb = (n + SA_TILE - 1) / SA_TILE;

    sa_hist_kernel<<<(unsigned)hb, SA_HTHREADS, 0, stream>>>(index, n, shift, bins, counts);
    sa_scan_kernel<<<1, SA_BINS, 0, stream>>>(bins, counts, cursor);
    sa_scatter_zero_kernel<<<(unsigned)(sb + zb), SA_HTHREADS, 0, stream>>>(
        index, n, shift, bins, cursor, buf, reinterpret_cast<float4*>(table), nvec, (int)sb);
    scatter_add_kernel<<<(unsigned)rb, SA_THREADS, 0, stream>>>(grad, buf, table, n);

    if (async_ok) cudaFreeAsync(p, stream);
    else          cudaFree(p);
}
