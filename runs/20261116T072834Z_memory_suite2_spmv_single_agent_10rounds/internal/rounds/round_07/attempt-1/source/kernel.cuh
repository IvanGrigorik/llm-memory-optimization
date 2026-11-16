// CSR SpMV, element-parallel within a warp, register-only reduction.
// A warp owns 32 consecutive rows and walks their CONTIGUOUS element range in batches of
// 32 -> col_idx/values loads are perfectly coalesced (measured 30% bytes/sector and 388 B
// per load instruction vs 3.2% / 121 B for thread-per-row).
// Row assignment without atomics: warp inclusive prefix sum of the products, then lane l
// (owner of row r0+l) extracts its slice as pre[last_lane] - pre[first_lane-1] with two
// shuffles. No shared memory, no atomics, no __syncwarp, and the loop bound is warp-uniform,
// so batches pipeline freely and every shuffle is uniform.
#pragma once
#include <cuda_runtime.h>

#define BLOCK 256

__global__ __launch_bounds__(BLOCK, 6) void spmv_kernel(const int* __restrict__ row_ptr,
                                                        const int* __restrict__ col_idx,
                                                        const float* __restrict__ values,
                                                        const float* __restrict__ x,
                                                        float* __restrict__ y, int rows) {
    const int lane = threadIdx.x & 31;
    const int gwar = (blockIdx.x * BLOCK + threadIdx.x) >> 5;
    const int nwar = (gridDim.x * BLOCK) >> 5;
    const int ngroups = (rows + 31) >> 5;
    const int BIG = 0x3fffffff;

    for (int g = gwar; g < ngroups; g += nwar) {
        const int r0 = g << 5;
        const int r = r0 + lane;
        int b, e;
        if (r < rows) {
            b = __ldg(&row_ptr[r]);
            e = __ldg(&row_ptr[r + 1]);
        } else {
            b = BIG;
            e = BIG;
        }

        const int gstart = __shfl_sync(0xffffffffu, b, 0);
        const int lastl = (rows - r0 < 32 ? rows - r0 : 32) - 1;
        const int gend = __shfl_sync(0xffffffffu, e, lastl);

        float acc = 0.0f;
#pragma unroll 2
        for (int base = gstart; base < gend; base += 32) {
            const int idx = base + lane;
            float p = 0.0f;
            if (idx < gend) {
                const int c = __ldg(&col_idx[idx]);
                const float v = __ldg(&values[idx]);
                p = v * __ldg(&x[c]);
            }
            float pre = p;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float t = __shfl_up_sync(0xffffffffu, pre, off);
                if (lane >= off) pre += t;
            }
            int s = (b > base ? b : base) - base;
            if (s > 31) s = 31;
            const int ee = (e < base + 32 ? e : base + 32) - 1 - base;
            const int eec = (ee < 0) ? 0 : ee;
            const int loc = (s > 0) ? (s - 1) : 0;
            const float hi = __shfl_sync(0xffffffffu, pre, eec);
            const float lov = __shfl_sync(0xffffffffu, pre, loc);
            const bool has = (e > base) && (b < base + 32);
            acc += has ? (hi - (s > 0 ? lov : 0.0f)) : 0.0f;
        }
        if (r < rows) y[r] = acc;
    }
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    (void)cols;
    (void)nnz;
    if (rows <= 0) return;
    const int ngroups = (rows + 31) >> 5;
    int grid = (ngroups + 7) / 8;
    if (grid > 142 * 6) grid = 142 * 6;
    if (grid < 1) grid = 1;
    spmv_kernel<<<grid, BLOCK, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
}
