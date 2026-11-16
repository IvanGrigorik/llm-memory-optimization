// Baseline CSR sparse matrix-vector product. Only this file is editable.
#pragma once
#include <cuda_runtime.h>

// CSR-scalar: one thread per row. Neighbouring threads walk different rows, so the col_idx/values loads of a warp
// are scattered, and a warp waits for its longest row.
__global__ void spmv_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
                            const float* __restrict__ values, const float* __restrict__ x, float* __restrict__ y,
                            int rows) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    float sum = 0.0f;
    for (int e = row_ptr[r]; e < row_ptr[r + 1]; ++e) sum += values[e] * x[col_idx[e]];
    y[r] = sum;
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    (void)cols;
    (void)nnz;
    spmv_kernel<<<(rows + 255) / 256, 256, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
}
