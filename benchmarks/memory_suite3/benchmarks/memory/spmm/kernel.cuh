// Baseline CSR sparse x dense matrix product (C = A * B). Only this file is editable.
#pragma once
#include <cuda_runtime.h>

// One thread per row. For each output column j the thread re-walks the whole row, so col_idx/values are re-read n times,
// and neighbouring threads read B rows of unrelated columns, so the B and C accesses of a warp are scattered.
__global__ void spmm_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
                            const float* __restrict__ values, const float* __restrict__ B, float* __restrict__ C,
                            int rows, int n) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    for (int j = 0; j < n; ++j) {
        float sum = 0.0f;
        for (int e = row_ptr[r]; e < row_ptr[r + 1]; ++e) sum += values[e] * B[(long long)col_idx[e] * n + j];
        C[(long long)r * n + j] = sum;
    }
}

inline void launch_spmm(const int* row_ptr, const int* col_idx, const float* values, const float* B, float* C,
                        int rows, int cols, int n, long long nnz, cudaStream_t stream) {
    (void)cols;
    (void)nnz;
    spmm_kernel<<<(rows + 255) / 256, 256, 0, stream>>>(row_ptr, col_idx, values, B, C, rows, n);
}
