// CSR SpMV: warp owns a small run of consecutive rows.
//   - the run's nnz span is contiguous, so values/col_idx are read COALESCED (lane stride 32),
//     which removes the sector-spread of one-thread-per-row (~10 wavefronts/element -> ~1.25).
//   - lane L owns row r0+L, so the per-element product is redistributed to its owner with
//     __shfl_sync(per-lane source lane). No row search, no atomics, no shared memory.
//   - rows longer than TMAX are split off into a warp-per-row kernel so no warp gets a huge span.
#pragma once
#include <cuda_runtime.h>
#include <limits.h>

#define WARP 32
#define TMAX 32

// ------------------------------------------------------------------ scratch
static int* g_buf = nullptr;
static size_t g_cap = 0;

inline void spmv_ensure_scratch(size_t need_ints) {
    if (need_ints <= g_cap) return;
    if (g_buf) { cudaFree(g_buf); g_buf = nullptr; g_cap = 0; }
    size_t cap = need_ints + (need_ints >> 1) + 1024;
    int* p = nullptr;
    if (cudaMalloc((void**)&p, cap * sizeof(int)) == cudaSuccess) { g_buf = p; g_cap = cap; }
}

// ------------------------------------------------------------------ classify
// one warp per 32-row chunk: emit descriptors (start_row,end_row) for maximal runs of rows with
// len <= TMAX, and append rows with len > TMAX to the long list.
__global__ void spmv_classify_kernel(const int* __restrict__ row_ptr, int rows, int nchunks,
                                     int* __restrict__ gdesc, int* __restrict__ gcount,
                                     int* __restrict__ longs, int* __restrict__ lcount) {
    const int lane = threadIdx.x & (WARP - 1);
    const int chunk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (chunk >= nchunks) return;
    const int r0 = chunk * WARP;
    const int n = min(WARP, rows - r0);
    int r = r0 + lane;
    int isl = 0;
    if (r < rows) isl = (row_ptr[r + 1] - row_ptr[r] > TMAX);
    const unsigned m = __ballot_sync(0xffffffffu, isl != 0);
    if (m == 0u && n == WARP) {                       // fast path: whole chunk short
        if (lane == 0) {
            const int idx = atomicAdd(gcount, 1);
            gdesc[2 * idx] = r0;
            gdesc[2 * idx + 1] = r0 + WARP;
        }
        return;
    }
    if (lane != 0) return;
    int k = 0;
    while (k < n) {
        const int s0 = row_ptr[r0 + k];
        if (row_ptr[r0 + k + 1] - s0 > TMAX) {
            const int idx = atomicAdd(lcount, 1);
            longs[idx] = r0 + k;
            ++k;
        } else {
            int j = k + 1;
            while (j < n && row_ptr[r0 + j + 1] - row_ptr[r0 + j] <= TMAX) ++j;
            const int idx = atomicAdd(gcount, 1);
            gdesc[2 * idx] = r0 + k;
            gdesc[2 * idx + 1] = r0 + j;
            k = j;
        }
    }
}

// ------------------------------------------------------------------ long rows
__global__ void spmv_long_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
                                 const float* __restrict__ values, const float* __restrict__ x,
                                 float* __restrict__ y, const int* __restrict__ longs,
                                 const int* __restrict__ lcount) {
    const int nlong = *lcount;
    const int lane = threadIdx.x & (WARP - 1);
    const int wpb = blockDim.x >> 5;
    int warp = blockIdx.x * wpb + (threadIdx.x >> 5);
    const int nwarps = gridDim.x * wpb;
    for (int i = warp; i < nlong; i += nwarps) {
        const int r = longs[i];
        const int s = row_ptr[r];
        const int e_end = row_ptr[r + 1];
        float sum = 0.0f;
        for (int e = s + lane; e < e_end; e += WARP)
            sum = fmaf(__ldcs(values + e), __ldg(x + __ldcs(col_idx + e)), sum);
        #pragma unroll
        for (int off = WARP / 2; off; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) __stcs(y + r, sum);
    }
}

// ------------------------------------------------------------------ short runs (main kernel)
__global__ void spmv_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
                            const float* __restrict__ values, const float* __restrict__ x, float* __restrict__ y,
                            const int* __restrict__ gdesc, const int* __restrict__ gcount) {
    const int lane = threadIdx.x & (WARP - 1);
    const int wpb = blockDim.x >> 5;
    int d = blockIdx.x * wpb + (threadIdx.x >> 5);
    const int nd = *gcount;
    const int nwarps = gridDim.x * wpb;
    for (; d < nd; d += nwarps) {
        const int r0 = gdesc[2 * d];
        const int r1 = gdesc[2 * d + 1];
        const int nrows = r1 - r0;
        const int ok = lane < nrows;
        const int rs = ok ? row_ptr[r0 + lane] : INT_MAX;          // lane's own row [rs, re)
        const int re = ok ? row_ptr[r0 + lane + 1] : INT_MAX;
        const int E0 = row_ptr[r0];
        const int E1 = row_ptr[r1];
        int mlen = ok ? min(re - rs, WARP) : 0;                    // max elements a lane takes per window
        #pragma unroll
        for (int off = WARP / 2; off; off >>= 1) mlen = max(mlen, __shfl_xor_sync(0xffffffffu, mlen, off));
        float acc = 0.0f;
        const int iters = (E1 - E0 + WARP - 1) >> 5;
        for (int i = 0; i < iters; ++i) {
            const int e0 = E0 + (i << 5);
            const int e = e0 + lane;
            const int ec = e < E1 ? e : E1 - 1;
            const float p = __ldcs(values + ec) * __ldg(x + __ldcs(col_idx + ec));
            int a = rs - e0; if (a < 0) a = 0; if (a > WARP) a = WARP;
            int b = re - e0; if (b < 0) b = 0; if (b > WARP) b = WARP;
            const int cnt = b - a;
            #pragma unroll 4
            for (int k = 0; k < mlen; ++k) {
                const float pv = __shfl_sync(0xffffffffu, p, a + k);
                acc += (k < cnt) ? pv : 0.0f;
            }
        }
        if (ok) __stcs(y + r0 + lane, acc);
    }
}

// ------------------------------------------------------------------ launcher
inline int spmv_sm_count() {
    static int sms = 0;
    if (!sms) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (sms <= 0) sms = 132;
    }
    return sms;
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    (void)cols;
    if (rows <= 0) return;
    const int nchunks = (rows + WARP - 1) / WARP;
    long long capL = nnz / (TMAX + 1) + 2;
    if (capL > (long long)rows) capL = rows;
    if (capL < 2) capL = 2;
    long long capD = (long long)nchunks + capL + 2;

    spmv_ensure_scratch((size_t)(2 + capL + 2 * capD));
    int* lcount = g_buf;
    int* gcount = g_buf + 1;
    int* longs = g_buf + 2;
    int* gdesc = g_buf + 2 + capL;

    cudaMemsetAsync(lcount, 0, 2 * sizeof(int), stream);
    spmv_classify_kernel<<<(nchunks + 7) / 8, 256, 0, stream>>>(row_ptr, rows, nchunks, gdesc, gcount,
                                                               longs, lcount);
    spmv_long_kernel<<<1136, 256, 0, stream>>>(row_ptr, col_idx, values, x, y, longs, lcount);
    long long need = (capD + 7) / 8;
    long long maxb = (long long)spmv_sm_count() * 8;
    int blocks = (int)(need < maxb ? need : maxb);
    if (blocks < 1) blocks = 1;
    spmv_kernel<<<blocks, 256, 0, stream>>>(row_ptr, col_idx, values, x, y, gdesc, gcount);
}
