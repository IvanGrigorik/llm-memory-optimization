// CSR SpMV, element-parallel within a warp, register-only segmented reduction.
// A warp owns 32 consecutive rows and walks their CONTIGUOUS element range in batches of
// 32 with ONE element per lane, so col_idx/values loads are perfectly coalesced (4 sectors
// per instruction, 26% bytes/sector, 15M load instructions).
// Row assignment needs no atomics/shared memory: a warp inclusive prefix sum of the products
// lets lane l (owner of row r0+l) extract its row's slice as pre[last_lane]-pre[first_lane-1].
// Final tuning: hoist EIGHT batches before any is used -> 8 gathers per warp in flight
// (round 7 had 2 -> 3.78 ms, round 8 had 4 -> 3.10 ms, still latency bound), with
// launch_bounds(256,4) so the wider register arrays do not spill, and a grid of exactly one
// resident wave.
#pragma once
#include <cuda_runtime.h>

#define BLOCK 256
#define K 8

__global__ __launch_bounds__(BLOCK, 4) void spmv_kernel(const int* __restrict__ row_ptr,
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
        for (int base = gstart; base < gend; base += 32 * K) {
            int idx[K];
            int c[K];
            float v[K];
            float p[K];
#pragma unroll
            for (int u = 0; u < K; ++u) {
                idx[u] = base + 32 * u + lane;
                c[u] = -1;
                v[u] = 0.0f;
                p[u] = 0.0f;
            }
#pragma unroll
            for (int u = 0; u < K; ++u)
                if (idx[u] < gend) c[u] = __ldg(&col_idx[idx[u]]);
#pragma unroll
            for (int u = 0; u < K; ++u)
                if (c[u] >= 0) v[u] = __ldg(&values[idx[u]]);
#pragma unroll
            for (int u = 0; u < K; ++u)
                if (c[u] >= 0) p[u] = v[u] * __ldg(&x[c[u]]);
#pragma unroll
            for (int u = 0; u < K; ++u) {
                const int bs = base + 32 * u;
                float pre = p[u];
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const float t = __shfl_up_sync(0xffffffffu, pre, off);
                    if (lane >= off) pre += t;
                }
                int s = (b > bs ? b : bs) - bs;
                if (s > 31) s = 31;
                const int ee = (e < bs + 32 ? e : bs + 32) - 1 - bs;
                const int eec = (ee < 0) ? 0 : ee;
                const int loc = (s > 0) ? (s - 1) : 0;
                const float hi = __shfl_sync(0xffffffffu, pre, eec);
                const float lov = __shfl_sync(0xffffffffu, pre, loc);
                const bool has = (e > bs) && (b < bs + 32);
                acc += has ? (hi - (s > 0 ? lov : 0.0f)) : 0.0f;
            }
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
    if (grid > 142 * 4) grid = 142 * 4;
    if (grid < 1) grid = 1;
    spmv_kernel<<<grid, BLOCK, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
}
