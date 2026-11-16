// CSR SpMV, element-parallel within a warp, register-only segmented reduction.
// A warp owns 32 consecutive rows and walks their CONTIGUOUS element range -> col_idx and
// values loads are perfectly coalesced.
// Each lane takes FOUR consecutive elements per pass, so one warp instruction covers 128
// elements and the segmented reduction is amortised over 128 elements instead of 32:
//   * one 5-step inclusive scan over the per-lane quadruple sums (5 shuffles)
//   * 4 shuffles to fetch the prefix at the row's last position
//   * 1 shfl_up to obtain the previous row's end prefix, which equals this row's exclusive
//     base (valid because b_l == e_{l-1})
// = 10 shuffles / 128 elements (0.078 per element) vs 7 / 32 (0.22) in round 8, whose top
// stall was mio_throttle 46.6%. The 4 per-lane gathers are independent, so 4 stay in flight.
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
        for (int base = gstart; base < gend; base += 128) {
            const int pos = base + 4 * lane;
            int c0 = -1, c1 = -1, c2 = -1, c3 = -1;
            if (pos < gend) c0 = __ldg(&col_idx[pos]);
            if (pos + 1 < gend) c1 = __ldg(&col_idx[pos + 1]);
            if (pos + 2 < gend) c2 = __ldg(&col_idx[pos + 2]);
            if (pos + 3 < gend) c3 = __ldg(&col_idx[pos + 3]);
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            if (c0 >= 0) p0 = __ldg(&values[pos]) * __ldg(&x[c0]);
            if (c1 >= 0) p1 = __ldg(&values[pos + 1]) * __ldg(&x[c1]);
            if (c2 >= 0) p2 = __ldg(&values[pos + 2]) * __ldg(&x[c2]);
            if (c3 >= 0) p3 = __ldg(&values[pos + 3]) * __ldg(&x[c3]);

            const float a = (p0 + p1) + (p2 + p3);
            float inc = a;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float t = __shfl_up_sync(0xffffffffu, inc, off);
                if (lane >= off) inc += t;
            }
            const float exc = inc - a;
            const float pre0 = exc + p0;
            const float pre1 = pre0 + p1;
            const float pre2 = pre1 + p2;
            const float pre3 = pre2 + p3;

            int ee = (e < base + 128 ? e : base + 128) - 1 - base;
            if (ee < 0) ee = 0;
            else if (ee > 127) ee = 127;
            const int sl = ee >> 2;
            const int sk = ee & 3;
            const float h0 = __shfl_sync(0xffffffffu, pre0, sl);
            const float h1 = __shfl_sync(0xffffffffu, pre1, sl);
            const float h2 = __shfl_sync(0xffffffffu, pre2, sl);
            const float h3 = __shfl_sync(0xffffffffu, pre3, sl);
            const float H = (sk == 0) ? h0 : (sk == 1 ? h1 : (sk == 2 ? h2 : h3));
            const float Hprev = __shfl_up_sync(0xffffffffu, H, 1);

            const bool has = (e > base) && (b < base + 128);
            acc += has ? (H - (b > base ? Hprev : 0.0f)) : 0.0f;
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
