// CSR SpMV, persistent blocks over nnz tiles of 2048 (256 threads x 8 striped elements).
// Next tile's col/value loads are prefetched right after the current products are staged,
// so their latency overlaps the current tile's row search and piece sums.
// Rows fully inside a tile are stored directly; rows crossing tile edges use atomicAdd into a zeroed y.
#pragma once
#include <cuda_runtime.h>

#define SPMV_THREADS 256
#define SPMV_EPT 8
#define SPMV_TILE (SPMV_THREADS * SPMV_EPT)

__device__ __forceinline__ void spmv_load_tile(int s, int e_end, int t, const int* __restrict__ col_idx,
                                               const float* __restrict__ values, int* cc, float* vv) {
#pragma unroll
    for (int j = 0; j < SPMV_EPT; ++j) {
        const int e = s + t + SPMV_THREADS * j;
        if (e < e_end) {
            cc[j] = __ldcs(col_idx + e);
            vv[j] = __ldcs(values + e);
        } else {
            cc[j] = 0;
            vv[j] = 0.0f;
        }
    }
}

__global__ void __launch_bounds__(SPMV_THREADS)
spmv_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
            const float* __restrict__ values, const float* __restrict__ x, float* __restrict__ y,
            int rows, int nnz) {
    __shared__ float sp[SPMV_TILE];
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int ntiles = (nnz + SPMV_TILE - 1) / SPMV_TILE;

    int cc[SPMV_EPT];
    float vv[SPMV_EPT];
    int tile = blockIdx.x;
    if (tile < ntiles) {
        const int s0 = tile * SPMV_TILE;
        spmv_load_tile(s0, min(s0 + SPMV_TILE, nnz), t, col_idx, values, cc, vv);
    }
    for (; tile < ntiles; tile += gridDim.x) {
        const int s = tile * SPMV_TILE;
        const int e_end = min(s + SPMV_TILE, nnz);

        // 1. Products of the current tile (gathers of x).
#pragma unroll
        for (int j = 0; j < SPMV_EPT; ++j) sp[t + SPMV_THREADS * j] = vv[j] * __ldg(x + cc[j]);

        // 2. Prefetch the next tile's matrix data into the freed registers.
        const int nt = tile + gridDim.x;
        if (nt < ntiles) {
            const int sn = nt * SPMV_TILE;
            spmv_load_tile(sn, min(sn + SPMV_TILE, nnz), t, col_idx, values, cc, vv);
        }

        // 3. ra = max r in [0, rows] with row_ptr[r] <= s. Each warp runs a 33-way search with ballots.
        int lo = 0, hi = rows + 1;
        while (hi - lo > 1) {
            const int len = hi - lo;
            const int p = lo + (int)(((long long)(lane + 1) * len) / 33);
            const bool valid = (p > lo) && (p < hi);
            int pv = 0;
            if (valid) pv = row_ptr[p];
            const bool tr = valid && (pv <= s);
            const bool fl = valid && (pv > s);
            const unsigned mt = __ballot_sync(0xffffffffu, tr);
            const unsigned mf = __ballot_sync(0xffffffffu, fl);
            if (mt) lo = __shfl_sync(0xffffffffu, p, 31 - __clz(mt));
            if (mf) hi = __shfl_sync(0xffffffffu, p, __ffs(mf) - 1);
        }
        const int ra = lo;
        __syncthreads();  // sp of this tile is ready

        // 4. Chunks of 256 rows, one row per thread. The next chunk is checked from row_ptr (uniform).
        for (int base = ra; ; base += SPMV_THREADS) {
            const int r = base + t;
            const bool inr = r < rows;
            int rs = 0, re = 0;
            if (inr) {
                rs = row_ptr[r];
                re = row_ptr[r + 1];
            }
            const int nxt = row_ptr[min(base + SPMV_THREADS, rows)];  // row_ptr[rows] = nnz >= e_end
            if (inr && rs < e_end) {
                const int ps = max(rs, s);
                const int pe = min(re, e_end);
                if (pe > ps) {
                    float sum = 0.0f;
#pragma unroll 4
                    for (int q = ps - s; q < pe - s; ++q) sum += sp[q];
                    if (rs >= s && re <= e_end) y[r] = sum;
                    else atomicAdd(y + r, sum);
                }
            }
            if (nxt >= e_end) break;
        }
        __syncthreads();  // sp is reused by the next tile
    }
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    (void)cols;
    if (rows <= 0) return;
    // Boundary rows accumulate with atomicAdd, so y must start at zero. Empty rows keep this zero.
    cudaMemsetAsync(y, 0, sizeof(float) * (size_t)rows, stream);
    if (nnz <= 0) return;
    const int ntiles = (int)((nnz + SPMV_TILE - 1) / SPMV_TILE);
    int dev = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    int grid = sms * 6;
    if (grid > ntiles) grid = ntiles;
    if (grid < 1) grid = 1;
    spmv_kernel<<<grid, SPMV_THREADS, 0, stream>>>(row_ptr, col_idx, values, x, y, rows, (int)nnz);
}
