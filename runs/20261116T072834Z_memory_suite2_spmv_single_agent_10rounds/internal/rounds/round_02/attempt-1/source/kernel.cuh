// CSR SpMV split by row length.
//  * spmv_kernel  : rows with len < THRESH, one thread per row, fully unrolled
//                   predicated loop so every warp runs exactly THRESH iterations
//                   and keeps up to THRESH gathers in flight.
//  * spmv_long_kernel : rows with len >= THRESH, one warp per row (32 gathers in
//                   parallel + warp tree reduction). Cheap coalesced row_ptr scan
//                   with __ballot so groups without long rows exit immediately.
// Both grid-stride so resident warps are reused instead of 77 waves of blocks.
#pragma once
#include <cuda_runtime.h>

#define THRESH 8
#define BLOCK 256
#define MAX_BLOCKS 852  // 142 SM * 6 resident blocks

__global__ __launch_bounds__(BLOCK, 6) void spmv_kernel(const int* __restrict__ row_ptr,
                                                        const int* __restrict__ col_idx,
                                                        const float* __restrict__ values,
                                                        const float* __restrict__ x,
                                                        float* __restrict__ y, int rows) {
    const int stride = gridDim.x * BLOCK;
    for (int r = blockIdx.x * BLOCK + threadIdx.x; r < rows; r += stride) {
        const int start = __ldg(&row_ptr[r]);
        const int len = __ldg(&row_ptr[r + 1]) - start;
        if (len >= THRESH) continue;  // long rows are handled by spmv_long_kernel
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < THRESH; ++k) {
            if (k < len) sum = fmaf(__ldg(&values[start + k]), __ldg(&x[__ldg(&col_idx[start + k])]), sum);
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
    const int gwarp = (blockIdx.x * BLOCK + threadIdx.x) >> 5;
    const int nwarp = (gridDim.x * BLOCK) >> 5;
    const int ngroups = (rows + 31) >> 5;

    for (int g = gwarp; g < ngroups; g += nwarp) {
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
    int grid1 = (rows + BLOCK - 1) / BLOCK;
    if (grid1 > MAX_BLOCKS) grid1 = MAX_BLOCKS;
    spmv_kernel<<<grid1, BLOCK, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);

    const int ngroups = (rows + 31) >> 5;
    int grid2 = (ngroups + 7) / 8;
    if (grid2 > MAX_BLOCKS) grid2 = MAX_BLOCKS;
    if (grid2 < 1) grid2 = 1;
    spmv_long_kernel<<<grid2, BLOCK, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
}
