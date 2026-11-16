// Scatter-add (embedding-bag backward) with duplicate indices: table[r][:] = sum over all
// i with index[i] == r of grad[i][:].  Round 2 base, edited this round.
//  * Unvectorized loads: the int32 index stream is read 4 values per thread with int4 loads
//    in the histogram and scatter passes, and the (row,pos) pair stream is read two pairs per
//    thread with int4 loads in the main kernel (scalar tails, alignment checked at run time).
//  * Global atomics: blocks are bucket aligned now, so a bucket with <= SA_TILE elements is
//    reduced inside ONE block and each of its rows is written exactly once with a plain
//    __stcs store: no atomic read-modify-write and no read of the table line.  Only oversized
//    buckets keep the 4-lane atomicAdd vector per run, spread over chunk blocks.
// The table is still cleared by cudaMemsetAsync, so untouched rows are zero and the atomic
// chunk blocks start from zero.  Bucket slots are padded to an even number of pairs (the
// scan runs over the padded counts) so every bucket start is 16 B aligned and neighbouring
// bucket ranges can never overlap.
#ifndef SCATTER_ADD_KERNEL_CUH
#define SCATTER_ADD_KERNEL_CUH
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

constexpr int SA_DIM      = 128;   // fixed row width
constexpr int SA_TILE     = 4096;  // elements per block (power of two)
constexpr int SA_THREADS  = 512;
constexpr int SA_WARPS    = SA_THREADS / 32;
constexpr int SA_SENT     = 0x7fffffff;  // padding key, sorts to the end
constexpr int SA_BINS     = 1024;  // row buckets (power of two)
constexpr int SA_HTILE    = 16384; // elements per scatter tile
constexpr int SA_HTHREADS = 256;

static_assert(SA_BINS == 1024, "scan layout");
static_assert(SA_TILE <= 8192, "shared budget");

__device__ __forceinline__ float4 sa_row(const float* __restrict__ grad, int pos, int lane) {
    return __ldcs(reinterpret_cast<const float4*>(grad + (long long)pos * SA_DIM) + lane);
}

// one row written exactly once: streaming store, the line is never read back
__device__ __forceinline__ void sa_store(int row, float4 v, int lane, float* __restrict__ table) {
    __stcs(reinterpret_cast<float4*>(table + (std::size_t)row * SA_DIM) + lane, v);
}

// one vector of atomics per reduced run (all lanes carry the same row)
__device__ __forceinline__ void sa_emit(int row, float4 acc, int lane, float* __restrict__ table) {
    float* dst = table + (std::size_t)row * SA_DIM + 4 * lane;
    atomicAdd(dst + 0, acc.x);
    atomicAdd(dst + 1, acc.y);
    atomicAdd(dst + 2, acc.z);
    atomicAdd(dst + 3, acc.w);
}

// sum of the grad rows listed in spos[j..e), 4 independent float4 loads in flight
__device__ __forceinline__ float4 sa_sum(const float* __restrict__ grad,
                                         const int* __restrict__ spos, int j, int e, int lane) {
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    int k = j;
    for (; k + 4 <= e; k += 4) {
        const float4 g0 = sa_row(grad, spos[k + 0], lane);
        const float4 g1 = sa_row(grad, spos[k + 1], lane);
        const float4 g2 = sa_row(grad, spos[k + 2], lane);
        const float4 g3 = sa_row(grad, spos[k + 3], lane);
        acc.x += (g0.x + g1.x) + (g2.x + g3.x);
        acc.y += (g0.y + g1.y) + (g2.y + g3.y);
        acc.z += (g0.z + g1.z) + (g2.z + g3.z);
        acc.w += (g0.w + g1.w) + (g2.w + g3.w);
    }
    for (; k < e; ++k) {
        const float4 g = sa_row(grad, spos[k], lane);
        acc.x += g.x; acc.y += g.y; acc.z += g.z; acc.w += g.w;
    }
    return acc;
}

// pass 1: elements per row bucket (int4 index loads)
__global__ void sa_hist_kernel(const int* __restrict__ index, long long n, int shift, int bins,
                               int* __restrict__ cnts) {
    __shared__ int sh[SA_BINS];
    const int t  = threadIdx.x;
    const int nt = blockDim.x;
    for (int i = t; i < SA_BINS; i += nt) sh[i] = 0;
    __syncthreads();
    const long long stride = (long long)gridDim.x * nt;
    const long long base   = (long long)blockIdx.x * nt + t;
    if ((reinterpret_cast<std::uintptr_t>(index) & 15u) == 0) {
        const long long n4 = n >> 2;
        for (long long i = base; i < n4; i += stride) {
            const int4 v = reinterpret_cast<const int4*>(index)[i];
            atomicAdd(&sh[v.x >> shift], 1);
            atomicAdd(&sh[v.y >> shift], 1);
            atomicAdd(&sh[v.z >> shift], 1);
            atomicAdd(&sh[v.w >> shift], 1);
        }
        for (long long i = (n4 << 2) + base; i < n; i += stride)
            atomicAdd(&sh[index[i] >> shift], 1);
    } else {
        for (long long i = base; i < n; i += stride)
            atomicAdd(&sh[index[i] >> shift], 1);
    }
    __syncthreads();
    for (int i = t; i < bins; i += nt)
        if (sh[i]) atomicAdd(&cnts[i], sh[i]);
}

// pass 2: scans -> bucket starts / cursors (over even-padded counts) and chunk offsets
__global__ void sa_scan_kernel(int bins, const int* __restrict__ cnts, int* __restrict__ off,
                               int* __restrict__ cursor, int* __restrict__ choff) {
    __shared__ int sh[SA_BINS];
    const int t = threadIdx.x;
    const int c = (t < bins) ? cnts[t] : 0;
    const int p = c + (c & 1);          // even slot count: keeps every bucket start 16 B aligned
    sh[t] = p;
    __syncthreads();
    for (int o = 1; o < SA_BINS; o <<= 1) {
        const int v = (t >= o) ? sh[t - o] : 0;
        __syncthreads();
        sh[t] += v;
        __syncthreads();
    }
    const int ex = sh[t] - p;           // exclusive prefix of the padded counts
    if (t < bins) { off[t] = ex; cursor[t] = ex; }

    const int nc = (c > SA_TILE) ? (c + SA_TILE - 1) / SA_TILE : 0;  // chunks of oversized buckets
    __syncthreads();
    sh[t] = nc;
    __syncthreads();
    for (int o = 1; o < SA_BINS; o <<= 1) {
        const int v = (t >= o) ? sh[t - o] : 0;
        __syncthreads();
        sh[t] += v;
        __syncthreads();
    }
    if (t < bins) choff[t] = sh[t] - nc;
    if (t == 0)   choff[bins] = sh[SA_BINS - 1];
}

// pass 3: scatter (row,pos) pairs into bucket order (int4 index loads)
__global__ void sa_scatter_kernel(const int* __restrict__ index, long long n, int shift, int bins,
                                  int* __restrict__ cursor, int2* __restrict__ buf) {
    __shared__ int sh[SA_BINS];
    const int t  = threadIdx.x;
    const int nt = blockDim.x;
    const int tiles = (int)((n + SA_HTILE - 1) / SA_HTILE);
    const int gx    = (int)gridDim.x;
    const bool vec  = ((reinterpret_cast<std::uintptr_t>(index) & 15u) == 0);

    for (int tile = (int)blockIdx.x; tile < tiles; tile += gx) {
        const long long b0 = (long long)tile * SA_HTILE;
        const int cnt = (int)((b0 + SA_HTILE <= n) ? SA_HTILE : (n - b0));
        for (int i = t; i < SA_BINS; i += nt) sh[i] = 0;
        __syncthreads();
        if (vec) {
            int i = 4 * t;
            for (; i + 3 < cnt; i += 4 * nt) {
                const int4 v = *reinterpret_cast<const int4*>(index + b0 + i);
                atomicAdd(&sh[v.x >> shift], 1);
                atomicAdd(&sh[v.y >> shift], 1);
                atomicAdd(&sh[v.z >> shift], 1);
                atomicAdd(&sh[v.w >> shift], 1);
            }
            for (; i < cnt; ++i) atomicAdd(&sh[index[b0 + i] >> shift], 1);
        } else {
            for (int i = t; i < cnt; i += nt) atomicAdd(&sh[index[b0 + i] >> shift], 1);
        }
        __syncthreads();
        for (int i = t; i < bins; i += nt)
            if (sh[i]) sh[i] = atomicAdd(&cursor[i], sh[i]);
        __syncthreads();
        if (vec) {
            int i = 4 * t;
            for (; i + 3 < cnt; i += 4 * nt) {
                const int4 v = *reinterpret_cast<const int4*>(index + b0 + i);
                int r = v.x; buf[atomicAdd(&sh[r >> shift], 1)] = make_int2(r, (int)(b0 + i));
                r = v.y;     buf[atomicAdd(&sh[r >> shift], 1)] = make_int2(r, (int)(b0 + i + 1));
                r = v.z;     buf[atomicAdd(&sh[r >> shift], 1)] = make_int2(r, (int)(b0 + i + 2));
                r = v.w;     buf[atomicAdd(&sh[r >> shift], 1)] = make_int2(r, (int)(b0 + i + 3));
            }
            for (; i < cnt; ++i) {
                const int r = index[b0 + i];
                buf[atomicAdd(&sh[r >> shift], 1)] = make_int2(r, (int)(b0 + i));
            }
        } else {
            for (int i = t; i < cnt; i += nt) {
                const int r = index[b0 + i];
                buf[atomicAdd(&sh[r >> shift], 1)] = make_int2(r, (int)(b0 + i));
            }
        }
        __syncthreads();
    }
}

// pass 4 (main): one block per bucket (or per chunk of an oversized bucket); sort the slice
// by row, reduce every equal-row run and store the row sum once (plain store) or atomically.
__global__ void __launch_bounds__(SA_THREADS, 3)
scatter_add_kernel(const float* __restrict__ grad, const int2* __restrict__ buf,
                   const int* __restrict__ off, const int* __restrict__ cnts,
                   const int* __restrict__ choff, float* __restrict__ table, int bins) {
    __shared__ int skey[SA_TILE];
    __shared__ int sval[SA_TILE];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bx   = (int)blockIdx.x;

    long long s;      // first pair of this block's slice
    int cnt;          // pairs in the slice, <= SA_TILE
    bool owner;

    if (bx < bins) {
        const int c = cnts[bx];
        if (c <= 0 || c > SA_TILE) return;   // empty, or oversized -> chunk blocks
        s = off[bx];
        cnt = c;
        owner = true;
    } else {
        const int gc = bx - bins;
        if (gc >= choff[bins]) return;
        int lb = 0, hb = bins - 1;           // largest b with choff[b] <= gc
        while (lb < hb) {
            const int mid = (lb + hb + 1) >> 1;
            if (choff[mid] <= gc) lb = mid; else hb = mid - 1;
        }
        const int c  = cnts[lb];
        const int e0 = (gc - choff[lb]) * SA_TILE;
        cnt = (c - e0 < SA_TILE) ? (c - e0) : SA_TILE;
        if (cnt <= 0) return;
        s = (long long)off[lb] + e0;
        owner = false;
    }

    // pair stream: two int2 per thread per step through an int4 load
    const int2* src = buf + s;
    if (cnt >= 2 && ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0)) {
        int i = 2 * tid;
        for (; i + 1 < cnt; i += 2 * SA_THREADS) {
            const int4 v = *reinterpret_cast<const int4*>(src + i);
            skey[i] = v.x; sval[i] = v.y;
            skey[i + 1] = v.z; sval[i + 1] = v.w;
        }
        if (tid == 0 && (cnt & 1)) {
            const int2 p = src[cnt - 1];
            skey[cnt - 1] = p.x; sval[cnt - 1] = p.y;
        }
    } else {
        for (int i = tid; i < cnt; i += SA_THREADS) {
            const int2 p = src[i];
            skey[i] = p.x; sval[i] = p.y;
        }
    }

    int P = 1;
    while (P < cnt) P <<= 1;
    for (int i = cnt + tid; i < P; i += SA_THREADS) { skey[i] = SA_SENT; sval[i] = 0; }
    __syncthreads();

    // bitonic sort of (row, pos) by row
    for (int size = 2; size <= P; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < P; i += SA_THREADS) {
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

    // every warp reduces the runs that START in its slice, so a run is emitted exactly once
    const int j0 = (int)((long long)warp * P / SA_WARPS);
    const int j1 = (int)((long long)(warp + 1) * P / SA_WARPS);
    int j = j0;
    while (j < j1 && j > 0 && skey[j] == skey[j - 1]) ++j;   // run owned by an earlier warp
    while (j < j1) {
        const int key = skey[j];
        int e = j + 1;
        while (e < P && skey[e] == key) ++e;
        if (key != SA_SENT) {
            const float4 acc = sa_sum(grad, sval, j, e, lane);
            if (owner) sa_store(key, acc, lane, table);
            else       sa_emit(key, acc, lane, table);
        }
        j = e;
    }
}

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n,
                               int num_rows, cudaStream_t stream) {
    if (num_rows <= 0) return;
    cudaMemsetAsync(table, 0, (std::size_t)num_rows * SA_DIM * sizeof(float), stream);
    if (n <= 0) return;

    // row buckets: <= SA_BINS ranges of (1 << shift) rows each
    long long want = (n + SA_TILE - 1) / SA_TILE;
    if (want < 1) want = 1;
    if (want > SA_BINS) want = SA_BINS;
    if (want > (long long)num_rows) want = (long long)num_rows;
    int shift = 0;
    while (((long long)num_rows >> shift) > want) ++shift;
    const int bins = (int)((((long long)num_rows - 1) >> shift) + 1);

    const std::size_t nbuf  = (std::size_t)n + 2 * SA_BINS + 2;   // padded, 16 B aligned slots
    const std::size_t bytes = nbuf * sizeof(int2) + (std::size_t)(4 * SA_BINS + 1) * sizeof(int);
    void* p = nullptr;
    const bool async_ok = (cudaMallocAsync(&p, bytes, stream) == cudaSuccess);
    if (!async_ok) {
        cudaGetLastError();
        if (cudaMalloc(&p, bytes) != cudaSuccess) { cudaGetLastError(); return; }
    }
    int2* buf    = reinterpret_cast<int2*>(p);
    int*  cnts   = reinterpret_cast<int*>(buf + nbuf);
    int*  off    = cnts + SA_BINS;
    int*  cursor = off + SA_BINS;
    int*  choff  = cursor + SA_BINS;      // SA_BINS + 1 entries
    cudaMemsetAsync(cnts, 0, SA_BINS * sizeof(int), stream);

    long long hb = (n + 8191) / 8192;              if (hb > 512) hb = 512;   if (hb < 1) hb = 1;
    long long sb = (n + SA_HTILE - 1) / SA_HTILE;  if (sb > 1024) sb = 1024;  if (sb < 1) sb = 1;
    const long long ntile = (n + SA_TILE - 1) / SA_TILE;
    long long cb = ntile + bins;                   if (cb < 1) cb = 1;       // upper bound

    sa_hist_kernel<<<(unsigned)hb, SA_HTHREADS, 0, stream>>>(index, n, shift, bins, cnts);
    sa_scan_kernel<<<1, SA_BINS, 0, stream>>>(bins, cnts, off, cursor, choff);
    sa_scatter_kernel<<<(unsigned)sb, SA_HTHREADS, 0, stream>>>(index, n, shift, bins, cursor, buf);
    scatter_add_kernel<<<(unsigned)(bins + cb), SA_THREADS, 0, stream>>>(
        grad, buf, off, cnts, choff, table, bins);

    if (async_ok) cudaFreeAsync(p, stream);
    else          cudaFree(p);
}

#endif
