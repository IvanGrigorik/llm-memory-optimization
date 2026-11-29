// CSR SpMV: one thread per row, but with cache-policy hints so the streamed matrix data
// (values/col_idx, ~1.1 GB) does not evict the small x vector (64 MB, fits in L2) from L2.
#pragma once
#include <cuda_runtime.h>

__global__ void spmv_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
                            const float* __restrict__ values, const float* __restrict__ x, float* __restrict__ y,
                            int rows) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const int start = __ldg(row_ptr + r);
    const int end = __ldg(row_ptr + r + 1);
    float sum = 0.0f;
    // unroll 8 so the 8 scalar accesses that share one 32B sector are issued together
    #pragma unroll 8
    for (int e = start; e < end; ++e) {
        const int c = __ldcs(col_idx + e);    // streaming: evict-first in L1/L2
        const float v = __ldcs(values + e);   // streaming: evict-first in L1/L2
        sum = fmaf(v, __ldg(x + c), sum);     // x: normal policy, stays L2-resident
    }
    y[r] = sum;
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    (void)cols;
    (void)nnz;
    spmv_kernel<<<(rows + 255) / 256, 256, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
}
