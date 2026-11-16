// CSR SpMV, element-parallel within a warp.
// A warp owns 32 consecutive rows and walks their CONTIGUOUS element range in batches
// of 32, so col_idx/values loads are fully coalesced (4 sectors per 32 elements instead
// of one scattered sector per lane). Each lane locates its element's row with a 5-step
// warp-shuffle binary search over the 33 row boundaries, then adds into a warp-private
// shared accumulator. Lane l finally writes y[r0+l], which is also coalesced.
// No length split, no warp reduction, no divergence: long rows just take more batches.
#pragma once
#include <cuda_runtime.h>

#define BLOCK 256
#define WARPS 8

__global__ __launch_bounds__(BLOCK, 6) void spmv_kernel(const int* __restrict__ row_ptr,
                                                        const int* __restrict__ col_idx,
                                                        const float* __restrict__ values,
                                                        const float* __restrict__ x,
                                                        float* __restrict__ y, int rows) {
    __shared__ float sacc[WARPS][32];
    const int lane = threadIdx.x & 31;
    const int w = threadIdx.x >> 5;
    float* acc = sacc[w];

    const int gwar = (blockIdx.x * BLOCK + threadIdx.x) >> 5;
    const int nwar = (gridDim.x * BLOCK) >> 5;
    const int ngroups = (rows + 31) >> 5;

    for (int g = gwar; g < ngroups; g += nwar) {
        const int r0 = g << 5;
        const int r = r0 + lane;
        int b, e;
        if (r < rows) {
            b = __ldg(&row_ptr[r]);
            e = __ldg(&row_ptr[r + 1]);
        } else {
            b = __ldg(&row_ptr[rows]);
            e = b;
        }
        __syncwarp();
        acc[lane] = 0.0f;
        __syncwarp();

        const int gstart = __shfl_sync(0xffffffffu, b, 0);
        const int last = (rows - r0 < 32 ? rows - r0 : 32) - 1;
        const int gend = __shfl_sync(0xffffffffu, e, last);

        for (int base = gstart; base < gend; base += 32) {
            const int idx = base + lane;
            const bool act = idx < gend;
            float p = 0.0f;
            if (act) {
                const int c = __ldg(&col_idx[idx]);
                const float v = __ldg(&values[idx]);
                p = v * __ldg(&x[c]);
            }
            // largest lo with row_ptr[r0+lo] <= idx  (5 steps resolve 33 boundaries)
            int lo = 0, hi = 32;
#pragma unroll
            for (int s = 0; s < 5; ++s) {
                const int mid = (lo + hi) >> 1;
                const int bm = __shfl_sync(0xffffffffu, b, mid);
                const bool le = (bm <= idx);
                lo = le ? mid : lo;
                hi = le ? hi : mid;
            }
            if (act) atomicAdd(&acc[lo], p);
        }
        __syncwarp();
        if (r < rows) y[r] = acc[lane];
    }
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    (void)cols;
    (void)nnz;
    if (rows <= 0) return;
    const int ngroups = (rows + 31) >> 5;
    int grid = (ngroups + WARPS - 1) / WARPS;
    if (grid > 142 * 6) grid = 142 * 6;
    if (grid < 1) grid = 1;
    spmv_kernel<<<grid, BLOCK, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
}
