// CSR SpMV, nnz-balanced tiles. Each block owns 2048 consecutive nonzeros.
// Products are staged in shared memory, then one thread per row piece sums its segment.
// Rows fully inside a tile are stored directly; rows crossing tile edges use atomicAdd into a zeroed y.
#pragma once
#include <cuda_runtime.h>

#define SPMV_THREADS 256
#define SPMV_EPT 8
#define SPMV_TILE (SPMV_THREADS * SPMV_EPT)

__global__ void __launch_bounds__(SPMV_THREADS)
spmv_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
            const float* __restrict__ values, const float* __restrict__ x, float* __restrict__ y,
            int rows, int nnz) {
    __shared__ float sp[SPMV_TILE];
    __shared__ int s_lo, s_hi;
    const int t = threadIdx.x;
    const int s = blockIdx.x * SPMV_TILE;
    const int e_end = min(s + SPMV_TILE, nnz);

    // 1. ra = max r in [0, rows] with row_ptr[r] <= s, via 257-way multi-probe search.
    int lo = 0, hi = rows + 1;
    while (hi - lo > 1) {
        if (t == 0) { s_lo = lo; s_hi = hi; }
        __syncthreads();
        const int len = hi - lo;
        const int p = lo + (int)(((long long)(t + 1) * len) / (SPMV_THREADS + 1));
        if (p > lo && p < hi) {
            if (row_ptr[p] <= s) atomicMax(&s_lo, p);
            else atomicMin(&s_hi, p);
        }
        __syncthreads();
        lo = s_lo; hi = s_hi;
        __syncthreads();
    }
    const int ra = lo;

    // 2. Products in striped (coalesced) order: pos = t + 256*j.
    int cc[SPMV_EPT];
    float vv[SPMV_EPT];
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
#pragma unroll
    for (int j = 0; j < SPMV_EPT; ++j) {
        sp[t + SPMV_THREADS * j] = vv[j] * __ldg(x + cc[j]);
    }
    __syncthreads();

    // 3. One thread per row piece inside the tile, processed in chunks of 256 rows.
    for (int base = ra; ; base += SPMV_THREADS) {
        const int r = base + t;
        bool act = false;
        int rs = 0, re = 0;
        if (r < rows) {
            rs = row_ptr[r];
            act = rs < e_end;
            if (act) re = row_ptr[r + 1];
        }
        if (act) {
            const int ps = max(rs, s);
            const int pe = min(re, e_end);
            if (pe > ps) {
                float sum = 0.0f;
                for (int q = ps - s; q < pe - s; ++q) sum += sp[q];
                if (rs >= s && re <= e_end) y[r] = sum;
                else atomicAdd(y + r, sum);
            }
        }
        if (__syncthreads_count(act) == 0) break;
    }
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    (void)cols;
    if (rows <= 0) return;
    // Boundary rows accumulate with atomicAdd, so y must start at zero. Empty rows keep this zero.
    cudaMemsetAsync(y, 0, sizeof(float) * (size_t)rows, stream);
    if (nnz <= 0) return;
    const int grid = (int)((nnz + SPMV_TILE - 1) / SPMV_TILE);
    spmv_kernel<<<grid, SPMV_THREADS, 0, stream>>>(row_ptr, col_idx, values, x, y, rows, (int)nnz);
}
