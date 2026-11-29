// Uniform warp-per-row CSR SpMV: one warp owns one row, so all loads inside a row are
// consecutive (coalesced sectors) and there is no intra-warp divergence.
// Long Pareto rows are automatically handled (the warp just loops) - no classify pass needed.
#pragma once
#include <cuda_runtime.h>

#define WARP 32

__global__ void spmv_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
                            const float* __restrict__ values, const float* __restrict__ x, float* __restrict__ y,
                            int rows) {
    const int lane = threadIdx.x & (WARP - 1);
    const int warps_per_block = blockDim.x >> 5;
    int w = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    const int nw = gridDim.x * warps_per_block;
    for (int r = w; r < rows; r += nw) {
        const int s = row_ptr[r];
        const int e_end = row_ptr[r + 1];
        float sum = 0.0f;
        #pragma unroll 4
        for (int e = s + lane; e < e_end; e += WARP)
            sum = fmaf(values[e], __ldg(x + col_idx[e]), sum);
        #pragma unroll
        for (int off = WARP / 2; off; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) y[r] = sum;
    }
}

inline int spmv_sm_count() {
    static int sms = 0;
    if (!sms) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (sms <= 0) sms = 132;
    }
    return sms;
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    (void)cols;
    (void)nnz;
    const int warps_per_block = 8;
    long long need_blocks = ((long long)rows + warps_per_block - 1) / warps_per_block;
    long long max_blocks = (long long)spmv_sm_count() * 8;   // full occupancy, persistent grid
    int blocks = (int)(need_blocks < max_blocks ? (need_blocks > 0 ? need_blocks : 1) : max_blocks);
    spmv_kernel<<<blocks, warps_per_block * 32, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
}
