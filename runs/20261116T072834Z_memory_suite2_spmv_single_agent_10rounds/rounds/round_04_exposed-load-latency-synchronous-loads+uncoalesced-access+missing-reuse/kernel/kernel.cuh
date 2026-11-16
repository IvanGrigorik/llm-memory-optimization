// CSR SpMV split by row length.
//  * spmv_kernel      : len < 32, one thread per row. First 8 elements are a fully
//                      unrolled predicated loop: every lane of a warp is active so the
//                      col_idx/values loads are contiguous across the warp, and the 8
//                      gathers are independent. A short dynamic loop covers len 8..31.
//  * spmv_long_kernel : len >= 32 (33% of nnz, mean ~47), one warp per row, inner loop
//                      hoisted 2 wide so a row waits one gather latency, not two.
#pragma once
#include <cuda_runtime.h>

#define THRESH 32
#define BLOCK 256
#define HEAD 8

__global__ __launch_bounds__(BLOCK, 6) void spmv_kernel(const int* __restrict__ row_ptr,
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
        for (int k = 0; k < HEAD; ++k)
            if (k < len) sum = fmaf(__ldg(&values[start + k]), __ldg(&x[__ldg(&col_idx[start + k])]), sum);
        for (int k = HEAD; k < len; ++k)
            sum = fmaf(__ldg(&values[start + k]), __ldg(&x[__ldg(&col_idx[start + k])]), sum);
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
            float s0 = 0.0f, s1 = 0.0f;
            for (int k = lane; k < li; k += 64) {
                const int e1 = k + 32;
                const bool b1 = e1 < li;
                const int c0 = __ldg(&col_idx[si + k]);
                const float v0 = __ldg(&values[si + k]);
                int c1 = 0;
                float v1 = 0.0f;
                if (b1) {
                    c1 = __ldg(&col_idx[si + e1]);
                    v1 = __ldg(&values[si + e1]);
                }
                const float p0 = __ldg(&x[c0]);
                float p1 = 0.0f;
                if (b1) p1 = __ldg(&x[c1]);
                s0 = fmaf(v0, p0, s0);
                s1 = fmaf(v1, p1, s1);
            }
            float sum = s0 + s1;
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
    int grid1 = (rows + BLOCK - 1) / BLOCK;
    if (grid1 > 142 * 6) grid1 = 142 * 6;
    spmv_kernel<<<grid1, BLOCK, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);

    const int ngroups = (rows + 31) >> 5;
    int grid2 = (ngroups + 7) / 8;
    if (grid2 > 142 * 6) grid2 = 142 * 6;
    if (grid2 < 1) grid2 = 1;
    spmv_long_kernel<<<grid2, BLOCK, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
}
