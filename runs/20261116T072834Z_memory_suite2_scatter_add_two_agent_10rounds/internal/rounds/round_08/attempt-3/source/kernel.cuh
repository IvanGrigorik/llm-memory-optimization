// Scatter-add (embedding-bag backward) with duplicate indices: table[r][:] = sum over all
// i with index[i] == r of grad[i][:].  Round 8 (repair 2).
//
// Round 8 vs round 7:
//   * Unfused: the oversized-bucket zeroing is fused into the scatter kernel (extra blocks of
//     the same launch), so one whole grid launch and its barrier disappear; those rows are
//     zeroed with write-back stores so the chunk blocks' atomic adds hit them in L2.
//   * Global atomics: the scatter kernel reuses its shared count array in place as the per-tile
//     reservation array (16 KB instead of 32 KB), and buckets are finer (SA_BINS = 4096, at
//     most 1024 rows each), which halves the pre-zeroed region of the hot buckets and evens
//     out the per-block cost.
//   * Producer-consumer: every row is written exactly once by its owner block (plain __stcs
//     store, zeros included) and only oversized buckets use atomics, so the reduce loop never
//     waits on another block's shared-memory round trip.
// Fixes vs the previous attempts: the single-block 4096-bin scan now writes the offsets and
// cursors for *all four* 1024-thread segments (the earlier version left cursor[1024..bins)
// uninitialised, which made the scatter write buf[] at garbage offsets -> illegal access), and
// the warp-aggregated __match_any_sync atomics are gone again (full masks on partially active
// grid-stride warps are undefined and hung the kernel).
#ifndef SCATTER_ADD_KERNEL_CUH
#define SCATTER_ADD_KERNEL_CUH
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM      = 128;   // fixed row width
constexpr int SA_TILE     = 4096;  // elements reduced per block
constexpr int SA_THREADS  = 512;
constexpr int SA_WARPS    = SA_THREADS / 32;
constexpr int SA_BINS     = 4096;  // row buckets (power of two)
constexpr int SA_MAXR     = 1024;  // max rows per bucket
constexpr int SA_SCANTHREADS = 1024;
constexpr int SA_HTILE    = 16384; // elements per scatter tile
constexpr int SA_HTHREADS = 256;

static_assert(SA_BINS == 4 * SA_SCANTHREADS, "scan layout");
static_assert(SA_MAXR == 2 * SA_THREADS, "row scan layout");
static_assert(SA_BINS * (long long)SA_MAXR >= 4194304LL, "bucket coverage");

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

// write-back zero: these rows are updated with atomics right after, keep them in L2
__device__ __forceinline__ void sa_zero_wb(int row, int lane, float* __restrict__ table) {
    reinterpret_cast<float4*>(table + (std::size_t)row * SA_DIM)[lane] =
        make_float4(0.f, 0.f, 0.f, 0.f);
}

__device__ __forceinline__ void sa_emit(int row, float4 acc, int lane, float* __restrict__ table) {
    float* dst = table + (std::size_t)row * SA_DIM + 4 * lane;
    atomicAdd(dst + 0, acc.x);
    atomicAdd(dst + 1, acc.y);
    atomicAdd(dst + 2, acc.z);
    atomicAdd(dst + 3, acc.w);
}

// 4 independent float4 grad loads in flight per warp
__device__ __forceinline__ float4 sa_sum(const float* __restrict__ grad,
                                         const int* __restrict__ spos,
                                         int j, int e, int lane) {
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
        const float4 gv = sa_row(grad, spos[k], lane);
        acc.x += gv.x; acc.y += gv.y; acc.z += gv.z; acc.w += gv.w;
    }
    return acc;
}

// inclusive scan of sh[0..rows), rows <= SA_MAXR, 4 contiguous elements per thread.
// Ends with a barrier so every thread sees the finished prefix sums.
__device__ __forceinline__ void sa_scan(int* __restrict__ sh, int rows, int tid, int lane,
                                        int warp, int* __restrict__ swarp) {
    const int i0 = 4 * tid;
    int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    if (i0     < rows) a0 = sh[i0];
    if (i0 + 1 < rows) a1 = sh[i0 + 1];
    if (i0 + 2 < rows) a2 = sh[i0 + 2];
    if (i0 + 3 < rows) a3 = sh[i0 + 3];
    a1 += a0; a2 += a1; a3 += a2;
    if (i0     < rows) sh[i0]     = a0;
    if (i0 + 1 < rows) sh[i0 + 1] = a1;
    if (i0 + 2 < rows) sh[i0 + 2] = a2;
    if (i0 + 3 < rows) sh[i0 + 3] = a3;

    int x = a3;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) swarp[warp] = x;
    __syncthreads();
    int add = x - a3;
    for (int w = 0; w < warp; ++w) add += swarp[w];
    if (i0     < rows) sh[i0]     += add;
    if (i0 + 1 < rows) sh[i0 + 1] += add;
    if (i0 + 2 < rows) sh[i0 + 2] += add;
    if (i0 + 3 < rows) sh[i0 + 3] += add;
    __syncthreads();
}

// first row whose cost (end offset + row index, or end offset) reaches target
__device__ __forceinline__ int sa_bound(const int* __restrict__ sh, int rows, int target,
                                        int with_rows) {
    int lo = 0, hi = rows;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        const int c = sh[mid] + (with_rows ? mid : 0);
        if (c < target) lo = mid + 1; else hi = mid;
    }
    return lo;
}

// row that owns element index j (largest r with sh[r] <= j)
__device__ __forceinline__ int sa_row_of(const int* __restrict__ sh, int rows, int j) {
    int lo = 0, hi = rows;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (sh[mid] <= j) lo = mid + 1; else hi = mid;
    }
    return lo - 1;
}

// counting sort of the block's element slice by relative row id, then the row reduction.
// owner == true : rows of the bucket are written exactly once (plain stores, zeros too).
// owner == false: element slice of an oversized bucket, atomic adds into pre-zeroed rows.
__device__ __forceinline__ void sa_process(const float* __restrict__ grad,
                                           const int2* __restrict__ buf,
                                           long long base, int cnt, int lo, int rows,
                                           bool owner, float* __restrict__ table,
                                           int* __restrict__ spos, int* __restrict__ sh,
                                           int* __restrict__ swarp,
                                           int tid, int lane, int warp) {
    __syncthreads();
    for (int r = tid; r < rows; r += SA_THREADS) sh[r] = 0;
    __syncthreads();
    for (int i = tid; i < cnt; i += SA_THREADS) {
        const int2 p = buf[base + i];
        atomicAdd(&sh[p.x - lo], 1);
    }
    __syncthreads();
    sa_scan(sh, rows, tid, lane, warp, swarp);
    if (tid == 0) sh[rows] = sh[rows - 1];       // total = end of the last row
    __syncthreads();
    for (int i = tid; i < cnt; i += SA_THREADS) {
        const int2 p = buf[base + i];            // L2 hit: the same slice was just read
        const int j = atomicAdd(&sh[p.x - lo], -1) - 1;
        spos[j] = p.y;
    }
    __syncthreads();

    if (owner) {
        const int total = cnt + rows;
        const int t0 = (int)((long long)warp * total / SA_WARPS);
        const int t1 = (int)((long long)(warp + 1) * total / SA_WARPS);
        const int r0 = sa_bound(sh, rows, t0, 1);
        const int r1 = sa_bound(sh, rows, t1, 1);
        for (int r = r0; r < r1; ++r) {
            const int j0 = sh[r], j1 = sh[r + 1];
            if (j0 == j1) { sa_zero(lo + r, lane, table); continue; }
            sa_store(lo + r, sa_sum(grad, spos, j0, j1, lane), lane, table);
        }
    } else {
        const int j0 = (int)((long long)warp * cnt / SA_WARPS);
        const int j1 = (int)((long long)(warp + 1) * cnt / SA_WARPS);
        if (j0 < j1) {
            const int r0 = sa_row_of(sh, rows, j0);
            const int r1 = sa_row_of(sh, rows, j1 - 1) + 1;
            for (int r = r0; r < r1; ++r) {
                int a = sh[r], b = sh[r + 1];
                if (a < j0) a = j0;
                if (b > j1) b = j1;
                if (a >= b) continue;
                sa_emit(lo + r, sa_sum(grad, spos, a, b, lane), lane, table);
            }
        }
    }
    __syncthreads();
}

// pass 1: elements per row bucket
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

// pass 2: exclusive scan -> offsets and cursors, plus the list of oversized buckets.
// One block, 4 contiguous buckets per thread, warp-shuffle scan (2 barriers total).
// Every bucket < bins gets its offset and cursor written (4 segments of 1024).
__global__ void sa_scan_kernel(int bins, int* __restrict__ off, int* __restrict__ cursor,
                               int2* __restrict__ biglist, int* __restrict__ nbig) {
    __shared__ int sh[SA_BINS];
    __shared__ int swarp[SA_SCANTHREADS / 32];
    const int t    = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;

    for (int i = t; i < SA_BINS; i += SA_SCANTHREADS)
        sh[i] = (i < bins) ? off[i] : 0;
    __syncthreads();

    const int i0 = 4 * t;                        // i0 + 3 < SA_BINS always
    int a0 = sh[i0], a1 = sh[i0 + 1], a2 = sh[i0 + 2], a3 = sh[i0 + 3];
    a1 += a0; a2 += a1; a3 += a2;
    sh[i0] = a0; sh[i0 + 1] = a1; sh[i0 + 2] = a2; sh[i0 + 3] = a3;

    int x = a3;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) swarp[warp] = x;
    __syncthreads();
    int add = x - a3;
    for (int w = 0; w < warp; ++w) add += swarp[w];
    sh[i0] += add; sh[i0 + 1] += add; sh[i0 + 2] += add; sh[i0 + 3] += add;
    __syncthreads();

    for (int i = t; i < bins; i += SA_SCANTHREADS) {
        const int p = (i > 0) ? sh[i - 1] : 0;   // sh[] is the inclusive prefix sum
        off[i]    = p;
        cursor[i] = p;
    }
    if (t == 0) {
        off[bins] = sh[bins - 1];
        int k = 0, prev = 0;
        for (int b = 0; b < bins; ++b) {
            const int cur = sh[b];
            const int c = cur - prev;
            prev = cur;
            if (c > SA_TILE) {
                const int nc = (c + SA_TILE - 1) / SA_TILE;
                for (int q = 0; q < nc; ++q) biglist[k++] = make_int2(b, q);
            }
        }
        *nbig = k;
    }
}

// pass 3: scatter (row,pos) pairs into bucket order; the extra blocks of the same launch
// zero the rows of the oversized buckets (they are updated with atomics by the main kernel).
__global__ void sa_scatter_kernel(const int* __restrict__ index, long long n, int shift, int bins,
                                  int* __restrict__ cursor, int2* __restrict__ buf,
                                  const int* __restrict__ off, float* __restrict__ table,
                                  int num_rows) {
    __shared__ int sh[SA_BINS];
    const int t  = threadIdx.x;
    const int nt = blockDim.x;
    const int tiles = (int)((n + SA_HTILE - 1) / SA_HTILE);
    const int gx    = (int)gridDim.x;

    if ((int)blockIdx.x >= tiles) {
        const int lane = t & 31;
        const int warp = t >> 5;
        const int nw   = nt >> 5;
        const int nz   = gx - tiles;
        if (nz <= 0 || nw <= 0) return;
        for (int b = (int)blockIdx.x - tiles; b < bins; b += nz) {
            const int c = off[b + 1] - off[b];
            if (c <= SA_TILE) continue;
            const int lo = b << shift;
            int hi = lo + (1 << shift);
            if (hi > num_rows) hi = num_rows;
            for (int r = lo + warp; r < hi; r += nw) sa_zero_wb(r, lane, table);
        }
        return;
    }

    for (int tile = (int)blockIdx.x; tile < tiles; tile += gx) {
        const long long b0 = (long long)tile * SA_HTILE;
        const int cnt = (int)((b0 + SA_HTILE <= n) ? SA_HTILE : (n - b0));
        for (int i = t; i < SA_BINS; i += nt) sh[i] = 0;
        __syncthreads();
        for (int i = t; i < cnt; i += nt) atomicAdd(&sh[index[b0 + i] >> shift], 1);
        __syncthreads();
        // reuse the count array in place as this tile's reservation base
        for (int i = t; i < bins; i += nt)
            if (sh[i]) sh[i] = atomicAdd(&cursor[i], sh[i]);
        __syncthreads();
        for (int i = t; i < cnt; i += nt) {
            const int r = index[b0 + i];
            const int j = atomicAdd(&sh[r >> shift], 1);
            buf[j] = make_int2(r, (int)(b0 + i));
        }
        __syncthreads();
    }
}

// generic fallback for row counts the tiled design cannot bucket (never used by the
// supported sizes): zero the table, then one warp per element does the 4-lane atomic add.
__global__ void sa_fallback_kernel(const float* __restrict__ grad, const int* __restrict__ index,
                                   float* __restrict__ table, long long n) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw   = blockDim.x >> 5;
    const long long stride = (long long)gridDim.x * nw;
    for (long long i = (long long)blockIdx.x * nw + warp; i < n; i += stride) {
        const float4 g = sa_row(grad, (int)i, lane);
        sa_emit(index[i], g, lane, table);
    }
}

// pass 4 (main)
__global__ void __launch_bounds__(SA_THREADS, 3)
scatter_add_kernel(const float* __restrict__ grad, const int2* __restrict__ buf,
                   const int* __restrict__ off, const int2* __restrict__ biglist,
                   const int* __restrict__ nbig, float* __restrict__ table,
                   int shift, int bins, int num_rows, int nchunk) {
    __shared__ int spos[SA_TILE];
    __shared__ int sh[SA_MAXR + 1];
    __shared__ int swarp[SA_WARPS];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int bx   = (int)blockIdx.x;

    if (bx < bins) {
        const int b   = bx;
        const int e0  = off[b];
        const int cnt = off[b + 1] - e0;
        const int lo  = b << shift;
        int hi = lo + (1 << shift);
        if (hi > num_rows) hi = num_rows;
        const int rows = hi - lo;
        if (rows <= 0) return;
        if (cnt > SA_TILE) return;                 // oversized bucket -> chunk blocks
        sa_process(grad, buf, e0, cnt, lo, rows, true, table, spos, sh, swarp, tid, lane, warp);
    } else {
        const int nb = *nbig;
        for (int jb = bx - bins; jb < nb; jb += nchunk) {
            const int2 w = biglist[jb];
            const int  b = w.x;
            const int  lo = b << shift;
            int hi = lo + (1 << shift);
            if (hi > num_rows) hi = num_rows;
            const int rows = hi - lo;
            const long long s = (long long)off[b] + (long long)w.y * SA_TILE;
            const long long e1 = off[b + 1];
            long long ee = s + SA_TILE;
            if (ee > e1) ee = e1;
            const int cnt = (int)(ee - s);
            if (rows <= 0 || cnt <= 0) continue;
            sa_process(grad, buf, s, cnt, lo, rows, false, table, spos, sh, swarp, tid, lane, warp);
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
    if ((long long)num_rows > (long long)SA_BINS * SA_MAXR) {   // outside the tiled design
        cudaMemsetAsync(table, 0, (std::size_t)num_rows * SA_DIM * sizeof(float), stream);
        long long fb = (n + SA_HTILE - 1) / SA_HTILE;
        if (fb > 1024) fb = 1024;
        if (fb < 1) fb = 1;
        sa_fallback_kernel<<<(unsigned)fb, SA_HTHREADS, 0, stream>>>(grad, index, table, n);
        return;
    }

    // row buckets: <= SA_BINS ranges of (1 << shift) rows each, and 1 << shift <= SA_MAXR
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
    void* p = nullptr;
    const bool async_ok = (cudaMallocAsync(&p, bytes, stream) == cudaSuccess);
    if (!async_ok) {
        cudaGetLastError();
        if (cudaMalloc(&p, bytes) != cudaSuccess) { cudaGetLastError(); return; }
    }
    int2* buf     = reinterpret_cast<int2*>(p);
    int*  off     = reinterpret_cast<int*>(buf + n);
    int*  cursor  = off + (SA_BINS + 2);
    int2* biglist = reinterpret_cast<int2*>(cursor + SA_BINS);
    int*  nbig    = reinterpret_cast<int*>(biglist + nbigmax);
    cudaMemsetAsync(off, 0, (SA_BINS + 2) * sizeof(int), stream);
    cudaMemsetAsync(cursor, 0, SA_BINS * sizeof(int), stream);

    const int stiles = (int)((n + SA_HTILE - 1) / SA_HTILE);
    long long hb = (n + 8191) / 8192;              if (hb > 512)  hb = 512;   if (hb < 1) hb = 1;
    long long zblocks = 256;                       if (zblocks > bins) zblocks = bins;
    long long cb = ntile;                          if (cb > 1024) cb = 1024;  if (cb < 1) cb = 1;

    sa_hist_kernel<<<(unsigned)hb, SA_HTHREADS, 0, stream>>>(index, n, shift, bins, off);
    sa_scan_kernel<<<1, SA_SCANTHREADS, 0, stream>>>(bins, off, cursor, biglist, nbig);
    sa_scatter_kernel<<<(unsigned)(stiles + (int)zblocks), SA_HTHREADS, 0, stream>>>(
        index, n, shift, bins, cursor, buf, off, table, num_rows);
    scatter_add_kernel<<<(unsigned)(bins + cb), SA_THREADS, 0, stream>>>(
        grad, buf, off, biglist, nbig, table, shift, bins, num_rows, (int)cb);

    if (async_ok) cudaFreeAsync(p, stream);
    else          cudaFree(p);
}

#endif