// CSR SpMV split by row length.
//  * spmv_kernel      : len < 32, one thread per row. Loop runs in batches of 8 with
//                      the col/value/gather loads explicitly hoisted into registers so
//                      8 gathers per thread are in flight; accumulation order kept.
//  * spmv_long_kernel : len >= 32 (6% of rows, ~69% of nnz, mean ~100), one warp per row
//                      so a row's gathers are 32-wide, plus warp tree reduction.
// Both grid-stride so resident warps are reused (no 77-wave block turnover).
#pragma once
#include <cuda_runtime.h>

#define THRESH 32
#define BLOCK 256
#define BATCH 8

__global__ __launch_bounds__(BLOCK, 5) void spmv_kernel(const int* __restrict__ row_ptr,
                                                      const int* __restrict__ col_idx,
                                                      const float* __restrict__ values,
                                                      const float* __restrict__ x,
                                                      float* __restrict__ y, int rows) {
    const int stride = gridDim.x * BLOCK;
    for (int r = blockIdx.x * BLOCK + threadIdx.x; r < rows; r += stride) {
        const int start = __ldg(&row_ptr[r]);
        const int len = __ldg(&row_ptr[r + 1]) - start;
        if (len >= THRESH) continue;  // handled by spmv_long_kernel
        float sum = 0.0f;
#pragma unroll
        for (int b = 0; b < THRESH; b += BATCH) {
            int c[BATCH];
            float v[BATCH];
            float p[BATCH];
#pragma unroll
            for (int j = 0; j < BATCH; ++j) c[j] = (b + j < len) ? __ldg(&col_idx[start + b + j]) : -1;
#pragma unroll
            for (int j = 0; j < BATCH; ++j) v[j] = (c[j] >= 0) ? __ldg(&values[start + b + j]) : 0.0f;
#pragma unroll
            for (int j = 0; j < BATCH; ++j) p[j] = (c[j] >= 0) ? __ldg(&x[c[j]]) : 0.0f;
#pragma unroll
            for (int j = 0; j < BATCH; ++j) sum = fmaf(v[j], p[j], sum);
        }
        y[r] = sum;
    }
}

__global__ __launch_bounds__(BLOCK) void spmv_long_kernel(const int* __restrict__ row_ptr,
                                                         const int* __restrict__ col_idx,
                                                         const float* __restrict__ values,
                                                         const float* __restrict__ x,
                                                         float* __restrict__ y, int rows) {
    const int lane = threadIdx.x & 31;
    const int gwar = (blockIdx.x * BLOCK + threadIdx.x) >> 5;
    const int nwar = (gridDim.x * BLOCK) >> 5;
    const int ngroups = (rows + 31) >> 5;

    for (int g = gwar; g < ngroups; g += nwar) {
        const int r = (g << 5) + lane;
        int start = 0, len = 0;
        if (r < rows) {
            start = __ldg(&row_ptr[r]);
            len = __ldg(&row_ptr[r + 1]) - start;
        }
        unsigned m = __ballot_sync(0xffffffffu, len >= THRESH);
        while (m) {
            const int i = __ffs((int)m) - 1;
            m &= m - 1;
            const int li = __shfl_sync(0xffffffffu, len, i);
            const int si = __shfl_sync(0xffffffffu, start, i);
            float sum = 0.0f;
            for (int k = lane; k < li; k += 32)
                sum = fmaf(__ldg(&values[si + k]), __ldg(&x[__ldg(&col_idx[si + k])]), sum);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
            if (lane == 0) y[(g << 5) + i] = sum;
        }
    }
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    (void)cols;
    (void)nnz;
    if (rows <= 0) return;
    const int MAX1 = 142 * 5;
    const int MAX2 = 142 * 6;
    int grid1 = (rows + BLOCK - 1) / BLOCK;
    if (grid1 > MAX1) grid1 = MAX1;
    spmv_kernel<<<grid1, BLOCK, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);

    const int ngroups = (rows + 31) >> 5;
    int grid2 = (ngroups + 7) / 8;
    if (grid2 > MAX2) grid2 = MAX2;
    if (grid2 < 1) grid2 = 1;
    spmv_long_kernel<<<grid2, BLOCK, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
}
