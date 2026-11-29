// Hybrid CSR SpMV:
//   pass 1: classify rows by length (len > T) into a compact list (atomic append)
//   pass 2: long rows -> one warp per row, coalesced strided loads + warp reduction
//   pass 3: short rows -> one thread per row (original scheme, kernel name kept as spmv_kernel)
// This removes the single-thread straggler on the Pareto tail (rows up to 65536).
#pragma once
#include <cuda_runtime.h>

#define LONG_T 64
#define WARP 32

// ---- scratch buffer for the long-row list (grown on demand, never holds results) ----
static int* g_long_buf = nullptr;
static size_t g_long_cap = 0;

inline void spmv_ensure_scratch(size_t need_ints) {
    if (need_ints <= g_long_cap) return;
    if (g_long_buf) { cudaFree(g_long_buf); g_long_buf = nullptr; g_long_cap = 0; }
    size_t cap = need_ints + (need_ints >> 1) + 1024;
    int* p = nullptr;
    if (cudaMalloc((void**)&p, cap * sizeof(int)) == cudaSuccess) { g_long_buf = p; g_long_cap = cap; }
}

__global__ void spmv_classify_kernel(const int* __restrict__ row_ptr, int rows,
                                     int* __restrict__ long_list, int* __restrict__ counter) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    if (row_ptr[r + 1] - row_ptr[r] > LONG_T) {
        int idx = atomicAdd(counter, 1);
        long_list[idx] = r;
    }
}

__global__ void spmv_long_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
                                 const float* __restrict__ values, const float* __restrict__ x,
                                 float* __restrict__ y, const int* __restrict__ long_list,
                                 const int* __restrict__ counter) {
    const int nlong = *counter;
    const int lane = threadIdx.x & (WARP - 1);
    const int warps_per_block = blockDim.x >> 5;
    int warp = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    const int nwarps = gridDim.x * warps_per_block;
    for (int i = warp; i < nlong; i += nwarps) {
        const int r = long_list[i];
        const int s = row_ptr[r];
        const int e_end = row_ptr[r + 1];
        float sum = 0.0f;
        for (int e = s + lane; e < e_end; e += WARP)
            sum = fmaf(values[e], __ldg(x + col_idx[e]), sum);
        #pragma unroll
        for (int off = WARP / 2; off; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) y[r] = sum;
    }
}

__global__ void spmv_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
                            const float* __restrict__ values, const float* __restrict__ x, float* __restrict__ y,
                            int rows) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const int s = row_ptr[r];
    const int e_end = row_ptr[r + 1];
    if (e_end - s > LONG_T) return;   // handled by the warp kernel
    float sum = 0.0f;
    #pragma unroll 4
    for (int e = s; e < e_end; ++e) sum = fmaf(values[e], __ldg(x + col_idx[e]), sum);
    y[r] = sum;
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    (void)cols;
    // upper bound on the number of rows longer than LONG_T
    long long bound = nnz / (LONG_T + 1) + 2;
    if (bound > (long long)rows) bound = rows;
    if (bound < 2) bound = 2;
    spmv_ensure_scratch((size_t)bound + 1);
    int* long_list = g_long_buf + 1;   // [0] = counter
    int* counter = g_long_buf;

    cudaMemsetAsync(counter, 0, sizeof(int), stream);
    int cblocks = (rows + 255) / 256;
    spmv_classify_kernel<<<cblocks, 256, 0, stream>>>(row_ptr, rows, long_list, counter);

    spmv_long_kernel<<<1136, 256, 0, stream>>>(row_ptr, col_idx, values, x, y, long_list, counter);
    spmv_kernel<<<(rows + 255) / 256, 256, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
}
