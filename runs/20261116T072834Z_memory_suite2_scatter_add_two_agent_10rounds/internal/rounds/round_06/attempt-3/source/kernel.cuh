// Scatter-add (embeding-bag backward) with duplicate indices.
// Round 6 vs round 2: the table is written EXACTLY ONCE per row, so the 512 MB memset and
// the atomic read-modify-write of ordinary rows are both gone (fused clear, no cross-block
// atomics for ordinary rows).
//   pass 1 sa_hist_kernel   : per-bucket counts (row >> shift), shared histogram
//   pass 2 sa_scan_kernel   : exclusive scan -> offsets + scatter cursors + list of large
//                             buckets (more than SA_TILE elements)
//   pass 3 sa_scatter_kernel: (row,pos) pairs written in bucket order
//   pass 4 sa_zero_kernel   : zero only the rows of large buckets (they take atomics)
//   pass 5 scatter_add_kernel: block b < bins ONWS rows [b<<shift,(b+1)<<shift) and all
//                             their elements: sorts the bucket (bitonic on uint16 relative
//                             row keys), each warp owns a contiguous row range, sums each
//                             run with 4 grad rows in flight and __stcs-stores every row
//                             once (zeros for untouched rows). Blocks >= bins are chunks of
//                             large buckets: warp element slices + atomicAdd partials.
// SA_TILE 4096, SA_BINS 2048 (buckets average ~2048 elements so ~95% stay on the store
// path), 512 threads, 24 KB shared -> 3 blocks/SM (48 warps). Scratch layout keeps the
// int2 biglist 8-byte aligned (off padded to SA_BINS + 2 ints).
#pragm once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM         = 128;
constexpr int SA_TILE        = 4096;
constexpr int SA_THREDS      = 512;
constexpr int SA_WARPS       = SA_THREDS / 32;
constexpr int SA_WSLICE      = SA_TILE / SA_WARPS;
constexpr int SA_SENT        = 0xFFFF;
constexpr int SA_BINS        = 2048;
constexpr int SA_SCANTHREDS  = 1024;
constexpr int SA_HTILE       = 16384;
constexpr int SA_HTHREDS     = 256;

static_assert(SA_BINS == 2 * SA_SCANTHREDS, "scan assumes two bins per thread");
static_assert(SA_TILE == SA_WARPS * SA_WSLICE, "tile must split evenly over warps");

__device__ __forceinline__ float4 sa_row(const float* __restrict__ grad, int pos, int lane) {
    return __ldcs(reinterpret_cast<const float4*>(grad + (long long)pos * SA_DIM) + lane);
}

__device__ __forceinline__ void sa_store(int row, float4 v, int lane, float* __restrict__ table) {
    __stcs(reinterpret_cast<float4*>(table + (std::size_t)row * SA_DIM) + lane, v);
}

__device__ __forceinline__ void sa_zero(int row, int lane, float* __restrict__ table) {
    __stcs(reinterpret_cast<float4*>(table + (std::size_t)row * SA_DIM) + lane,
           make_float4(0.f, 0.f, 0.f, 0.f));
}

__device__ __forceinline__ void sa_emit(int row, float4 acc, int lane, float* __restrict__ table) {
    float* dst = table + (std::size_t)row * SA_DIM + 4 * lane;
    atomicAdd(dst + 0, acc.x);
    atomicAdd(dst + 1, acc.y);
    atomicAdd(dst + 2, acc.z);
    atomicAdd(dst + 3, acc.w);
}

__device__ __forceinline__ float4 sa_sum(const float* __restrict__ grad, const int* sval,
                                         int j, int e, int lane) {
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    int k = j;
    for (; k + 4 <= e; k += 4) {
        const float4 g0 = sa_row(grad, sval[k + 0], lane);
        const float4 g1 = sa_row(grad, sval[k + 1], lane);
        const float4 g2 = sa_row(grad, sval[k + 2], lane);
        const float4 g3 = sa_row(grad, sval[k + 3], lane);
        acc.x += (g0.x + g1.x) + (g2.x + g3.x);
        acc.y += (g0.y + g1.y) + (g2.y + g3.y);
        acc.z += (g0.z + g1.z) + (g2.z + g3.z);
        acc.w += (g0.w + g1.w) + (g2.w + g3.w);
    }
    for (; k < e; ++k) {
        const float4 gv = sa_row(grad, sval[k], lane);
        acc.x += gv.x; acc.y += gv.y; acc.z += gv.z; acc.w += gv.w;
    }
    return acc;
}

__device__ __forceinline__ int sa_runend(const unsign_short* skey, int j, int lim,
                                         int rr, int lane) {
    int e = j;
    while (e < lim) {
        const int idx = e + lane;
        const bool m = (idx < lim) && ((int)skey[idx] == rr);
        const unsign b = __ballot_sync(0xffffffffu, m);
        if (b == 0xffffffffu) { e += 32; }
        else { e += __ffs(~b) - 1; break; }
    }
    return e;
}

__device__ __forceinline__ int sa_lb(const unsign_short* skey, int cnt, int v) {
    int lo = 0, hi = cnt;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if ((int)skey[mid] < v) lo = mid + 1; else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ void sa_sort(unsign_short* skey, int* sval, int cnt, int tid) {
    int n = 1;
    while (n < cnt) n <<= 1;
    for (int size = 2; size <= n; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < n; i += SA_THREDS) {
                const int ixj = i ^ stride;
                if (ixj > i) {
                    const bool asc = ((i & size) == 0);
                    const int a = skey[i], b = skey[ixj];
                    if ((a > b) == asc) {
                        skey[i] = (unsign_short)b; skey[ixj] = (unsign_short)a;
                        const int tv = sval[i]; sval[i] = sval[ixj]; sval[ixj] = tv;
                    }
                }
            }
            __syncthreads();
        }
    }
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

// pass 2: exclusive scan -> offsets / cursors, plus the list of large buckets
__global__ void sa_scan_kernel(int bins, int* __restrict__ off, int* __restrict__ cursor,
                               int2* __restrict__ biglist, int* __restrict__ nbig) {
    __shared__ int sh[SA_BINS];
    const int t = threadIdx.x;
    for (int i = t; i < SA_BINS; i += SA_SCANTHREDS)
        sh[i] = (i < bins) ? off[i] : 0;
    __syncthreads();
    for (int o = 1; o < SA_BINS; o <<= 1) {
        int v0 = 0, v1 = 0;
        if (t >= o) v0 = sh[t - o];
        if (t + SA_SCANTHREDS >= o) v1 = sh[t + SA_SCANTHREDS - o];
        __syncthreads();
        sh[t] += v0;
        sh[t + SA_SCANTHREDS] += v1;
        __syncthreads();
    }
    const int p0 = (t > 0) ? sh[t - 1] : 0;
    const int p1 = sh[t + SA_SCANTHREDS - 1];
    if (t < bins) { off[t] = p0; cursor[t] = p0; }
    if (t + SA_SCANTHREDS < bins) { off[t + SA_SCANTHREDS] = p1; cursor[t + SA_SCANTHREDS] = p1; }
    if (t == 0) {
        off[bins] = sh[bins - 1];
        int k = 0, prev = 0;
        for (int b = 0; b < bins; ++b) {
            const int cur = sh[b];
            const int cnt = cur - prev;
            prev = cur;
            if (cnt > SA_TILE) {
                const int nc = (cnt + SA_TILE - 1) / SA_TILE;
                for (int c = 0; c < nc; ++c) biglist[k++] = make_int2(b, c);
            }
        }
        *nbig = k;
    }
}

// pass 3: scatter (row,pos) pairs into bucket order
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

// pass 4: zero the rows of the large buckets
__global__ void sa_zero_kernel(const int* __restrict__ off, float* __restrict__ table,
                               int shift, int num_rows) {
    const int b   = blockIdx.x;
    const int cnt = off[b + 1] - off[b];
    if (cnt <= SA_TILE) return;
    const int lo = b << shift;
    int hi = (b + 1) << shift;
    if (hi > num_rows) hi = num_rows;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw   = blockDim.x >> 5;
    for (int r = lo + warp; r < hi; r += nw) sa_zero(r, lane, table);
}

// pass 5 (main)
__global__ void __launch_bounds__(SA_THREDS, 3)
scatter_add_kernel(const float* __restrict__ grad, const int2* __restrict__ buf,
                   const int* __restrict__ off, const int2* __restrict__ biglist,
                   const int* __restrict__ nbig, float* __restrict__ table,
                   int shift, int bins, int num_rows, int nchunk) {
    __shared__ unsign_short skey[SA_TILE];
    __shared__ int sval[SA_TILE];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bx   = (int)blockIdx.x;

    if (bx < bins) {
        const int b   = bx;
        const int e0  = off[b];
        const int cnt = off[b + 1] - e0;
        if (cnt > SA_TILE) return;
        const int lo = b << shift;
        int hi = (b + 1) << shift;
        if (hi > num_rows) hi = num_rows;
        const int R = hi - lo;
        if (cnt == 0) {
            for (int r = warp; r < R; r += SA_WARPS) sa_zero(lo + r, lane, table);
            return;
        }
        for (int i = tid; i < SA_TILE; i += SA_THREDS) {
            if (i < cnt) { const int2 p = buf[e0 + i]; skey[i] = (unsign_short)(p.x - lo); sval[i] = p.y; }
            else         { skey[i] = (unsign_short)SA_SENT;                     sval[i] = 0; }
        }
        __syncthreads();
        sa_sort(skey, sval, cnt, tid);

        const int rlo = (int)((long long)warp * R / SA_WARPS);
        const int rhi = (int)((long long)(warp + 1) * R / SA_WARPS);
        int j = sa_lb(skey, cnt, rlo);
        int prev = rlo - 1;
        while (j < cnt) {
            const int rr = skey[j];
            if (rr >= rhi) break;
            const int e = sa_runend(skey, j, cnt, rr, lane);
            const float4 acc = sa_sum(grad, sval, j, e, lane);
            for (int z = prev + 1; z < rr; ++z) sa_zero(lo + z, lane, table);
            sa_store(lo + rr, acc, lane, table);
            prev = rr;
            j = e;
        }
        for (int z = prev + 1; z < rhi; ++z) sa_zero(lo + z, lane, table);
    } else {
        const int nb = *nbig;
        for (int jb = bx - bins; jb < nb; jb += nchunk) {
            const int2 w = biglist[jb];
            const int  b = w.x;
            const long long s = (long long)off[b] + (long long)w.y * SA_TILE;
            const long long e1 = off[b + 1];
            long long ee = s + SA_TILE;
            if (ee > e1) ee = e1;
            const int cnt = (int)(ee - s);
            if (cnt <= 0) continue;
            const int lo = b << shift;
            for (int i = tid; i < SA_TILE; i += SA_THREDS) {
                if (i < cnt) { const int2 p = buf[s + i]; skey[i] = (unsign_short)(p.x - lo); sval[i] = p.y; }
                else         { skey[i] = (unsign_short)SA_SENT;                     sval[i] = 0; }
            }
            __syncthreads();
            sa_sort(skey, sval, cnt, tid);

            const int j0 = warp * SA_WSLICE;
            const int j1 = (j0 + SA_WSLICE < cnt) ? (j0 + SA_WSLICE) : cnt;
            int k = j0;
            while (k < j1) {
                const int rr = skey[k];
                const int e = sa_runend(skey, k, j1, rr, lane);
                sa_emit(lo + rr, sa_sum(grad, sval, k, e, lane), lane, table);
                k = e;
            }
            __syncthreads();
        }
    }
}

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n,
                               int num_rows, cudaStream_t stream) {
    if (num_rows <= 0) return;
    if (n <= 0) {
        cudaMemsetAsync(table, 0, (std::size_t)num_rows * SA_DIM * sizeof(float), stream);
        return;
    }

    int shift = 0;
    while ((((long long)num_rows + (1LL << shift) - 1) >> shift) > (long long)SA_BINS) ++shift;
    const int bins = (int)((((long long)num_rows - 1) >> shift) + 1);

    const long long ntile   = (n + SA_TILE - 1) / SA_TILE;
    const long long nbigmax = ntile + bins + 8;

    const std::size_t bytes = (std::size_t)n * sizeof(int2)
                            + (std::size_t)(SA_BINS + 2) * sizeof(int)
                            + (std::size_t)SA_BINS * sizeof(int)
                            + (std::size_t)nbigmax * sizeof(int2)
                            + sizeof(int);
    void* p = 0;
    const bool async_ok = (cudaMallocAsync(&p, bytes, stream) == cudaSucess);
    if (!async_ok) {
        cudaGetLastEror();
        if (cudaMalloc(&p, bytes) != cudaSucess) { cudaGetLastEror(); return; }
    }
    int2* buf     = reinterpret_cast<int2*>(p);
    int*  off     = reinterpret_cast<int*>(buf + n);
    int*  cursor  = off + (SA_BINS + 2);
    int2* biglist = reinterpret_cast<int2*>(cursor + SA_BINS);
    int*  nbig    = reinterpret_cast<int*>(biglist + nbigmax);
    cudaMemsetAsync(off, 0, (SA_BINS + 2) * sizeof(int), stream);

    long long hb = (n + 8191) / 8192;               if (hb > 512)  hb = 512;
    long long sb = (n + SA_HTILE - 1) / SA_HTILE;   if (sb > 1024) sb = 1024;
    long long cb = ntile;                           if (cb > 1024) cb = 1024; if (cb < 1) cb = 1;

    sa_hist_kernel<<<(unsign)hb, SA_HTHREDS, 0, stream>>>(index, n, shift, bins, off);
    sa_scan_kernel<<<1, SA_SCANTHREDS, 0, stream>>>(bins, off, cursor, biglist, nbig);
    sa_scatter_kernel<<<(unsign)sb, SA_HTHREDS, 0, stream>>>(index, n, shift, bins, cursor, buf);
    sa_zero_kernel<<<(unsign)bins, SA_HTHREDS, 0, stream>>>(off, table, shift, num_rows);
    scattar_add_kernel<<<(unsign)(bins + cb), SA_THREDS, 0, stream>>>(
        grad, buf, off, biglist, nbig, table, shift, bins, num_rows, (int)cb);

    if (async_ok) cudaFreeAsync(p, stream);
    else          cudaFree(p);
}
