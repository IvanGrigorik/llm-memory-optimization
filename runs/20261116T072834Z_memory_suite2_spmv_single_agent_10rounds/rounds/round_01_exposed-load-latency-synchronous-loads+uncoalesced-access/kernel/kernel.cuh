// CSR SpMV: one thread per row, inner loop manually pipelined 8-wide so the
// col_idx/values/x loads of 8 elements are in flight at once instead of the
// baseline's serial col_idx -> x dependency chain.
#pragma once
#include <cuda_runtime.h>

#define UNROLL 8
#define BLOCK 256

__global__ __launch_bounds__(BLOCK) void spmv_kernel(const int* __restrict__ row_ptr,
                                                     const int* __restrict__ col_idx,
                                                     const float* __restrict__ values,
                                                     const float* __restrict__ x,
                                                     float* __restrict__ y, int rows) {
    const int r = blockIdx.x * BLOCK + threadIdx.x;
    if (r >= rows) return;

    const int start = __ldg(&row_ptr[r]);
    const int end = __ldg(&row_ptr[r + 1]);

    float sum = 0.0f;
    int e = start;

    // Pipelined body: 8 independent index loads, 8 independent value loads, then
    // 8 gathers. Accumulation stays in original order (bitwise same as baseline).
    for (; e + (UNROLL - 1) < end; e += UNROLL) {
        int c[UNROLL];
        float v[UNROLL];
#pragma unroll
        for (int k = 0; k < UNROLL; ++k) c[k] = __ldg(&col_idx[e + k]);
#pragma unroll
        for (int k = 0; k < UNROLL; ++k) v[k] = __ldg(&values[e + k]);
#pragma unroll
        for (int k = 0; k < UNROLL; ++k) sum = fmaf(v[k], __ldg(&x[c[k]]), sum);
    }
    for (; e < end; ++e) sum = fmaf(__ldg(&values[e]), __ldg(&x[__ldg(&col_idx[e])]), sum);

    y[r] = sum;
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    (void)cols;
    (void)nnz;
    const int grid = (rows + BLOCK - 1) / BLOCK;
    spmv_kernel<<<grid, BLOCK, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
}
