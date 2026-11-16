// CSR SpMV, persistent blocks over nnz tiles of 2048 (256 threads x 8 striped elements).
// Next tile's col/value loads are prefetched after the current products are staged.
// Row pieces: each thread sums up to 8 elements (fixed loop); longer pieces are finished by the whole warp.
// Rows fully inside a tile are stored directly; rows crossing tile edges use atomicAdd into a zeroed y.
#pragma once
#include <cuda_runtime.h>

#define SPMV_THREADS 256
#define SPMV_EPT 8
#define SPMV_TILE (SPMV_THREADS * SPMV_EPT)
#define SPMV_K 8
#define SPMV_FULL 0xffffffffu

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

        // 1. Products of the current tile.
#pragma unroll
        for (int j = 0; j < SPMV_EPT; ++j) sp[t + SPMV_THREADS * j] = vv[j] * __ldg(x + cc[j]);

        // 2. Prefetch the next tile's matrix data.
        const int nt = tile + gridDim.x;
        if (nt < ntiles) {
            const int sn = nt * SPMV_TILE;
            spmv_load_tile(sn, min(sn + SPMV_TILE, nnz), t, col_idx, values, cc, vv);
        }

        // 3. ra = max r in [0, rows] with row_ptr[r] <= s (warp-level 33-way search).
        int lo = 0, hi = rows + 1;
        while (hi - lo > 1) {
            const int len = hi - lo;
            const int p = lo + (int)(((long long)(lane + 1) * len) / 33);
            const bool valid = (p > lo) && (p < hi);
            int pv = 0;
            if (valid) pv = row_ptr[p];
            const bool tr = valid && (pv <= s);
            const bool fl = valid && (pv > s);
            const unsigned mt = __ballot_sync(SPMV_FULL, tr);
            const unsigned mf = __ballot_sync(SPMV_FULL, fl);
            if (mt) lo = __shfl_sync(SPMV_FULL, p, 31 - __clz(mt));
            if (mf) hi = __shfl_sync(SPMV_FULL, p, __ffs(mf) - 1);
        }
        const int ra = lo;
        __syncthreads();  // sp of this tile is ready

        // 4. Chunks of 256 rows, one row per thread. Next chunk checked uniformly from row_ptr.
        for (int base = ra; ; base += SPMV_THREADS) {
            const int r = base + t;
            const bool inr = r < rows;
            int rs = 0, re = 0;
            if (inr) {
                rs = row_ptr[r];
                re = row_ptr[r + 1];
            }
            const int nxt = row_ptr[min(base + SPMV_THREADS, rows)];

            bool has = false, comp = false, left = false;
            int a = 0, len = 0;
            float partial = 0.0f;
            if (inr && rs < e_end) {
                const int ps = max(rs, s);
                const int pe = min(re, e_end);
                if (pe > ps) {
                    has = true;
                    a = ps - s;
                    len = pe - ps;
                    comp = (rs >= s) && (re <= e_end);
                    left = len > SPMV_K;
                    const int K = left ? SPMV_K : len;
#pragma unroll
                    for (int k = 0; k < SPMV_K; ++k)
                        if (k < K) partial += sp[a + k];
                }
            }
            if (has && !left) {
                if (comp) y[r] = partial;
                else atomicAdd(y + r, partial);
            }
            // Long pieces: the warp finishes them one at a time.
            unsigned m = __ballot_sync(SPMV_FULL, left);
            while (m) {
                const int i = __ffs(m) - 1;
                m &= m - 1;
                const int st = __shfl_sync(SPMV_FULL, a, i) + SPMV_K;
                const int rem = __shfl_sync(SPMV_FULL, len, i) - SPMV_K;
                const float pt = __shfl_sync(SPMV_FULL, partial, i);
                const int row_i = __shfl_sync(SPMV_FULL, r, i);
                const bool comp_i = __shfl_sync(SPMV_FULL, (int)comp, i) != 0;
                float acc = 0.0f;
                for (int q = lane; q < rem; q += 32) acc += sp[st + q];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(SPMV_FULL, acc, off);
                if (lane == 0) {
                    const float tot = pt + acc;
                    if (comp_i) y[row_i] = tot;
                    else atomicAdd(y + row_i, tot);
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
