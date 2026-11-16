// Warp-per-row CSR SpMV. Each warp owns 4 consecutive rows: values/col_idx are read with
// fully coalesced 32-lane rounds (no intra-warp row-length divergence), 4 rows in flight per
// warp give memory-level parallelism, and a shuffle reduction produces y[r].
#pragma once
#include <cuda_runtime.h>

namespace {
constexpr int kThreads = 256;
constexpr int kUnroll = 4;

__device__ __forceinline__ float warp_reduce_add(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}
}  // namespace

__global__ void __launch_bounds__(kThreads) spmv_kernel(const int* __restrict__ row_ptr,
                                                        const int* __restrict__ col_idx,
                                                        const float* __restrict__ values,
                                                        const float* __restrict__ x,
                                                        float* __restrict__ y, int rows) {
    const int lane = threadIdx.x & 31;
    const int nwarps = (gridDim.x * kThreads) >> 5;
    const int warp = (blockIdx.x * kThreads + threadIdx.x) >> 5;
    const int stride = nwarps * kUnroll;

    for (int r0 = warp * kUnroll; r0 < rows; r0 += stride) {
        int st[kUnroll], len[kUnroll];
#pragma unroll
        for (int k = 0; k < kUnroll; ++k) {
            const int r = r0 + k;
            if (r < rows) {
                const int s = __ldg(row_ptr + r);
                st[k] = s;
                len[k] = __ldg(row_ptr + r + 1) - s;
            } else {
                st[k] = 0;
                len[k] = 0;
            }
        }

        float acc[kUnroll];
#pragma unroll
        for (int k = 0; k < kUnroll; ++k) acc[k] = 0.0f;

        {  // short rows (<= 32 nnz): one coalesced 32-lane round per row
            float v[kUnroll];
            int c[kUnroll];
            bool act[kUnroll];
#pragma unroll
            for (int k = 0; k < kUnroll; ++k) {
                act[k] = (len[k] <= 32) && (lane < len[k]);
                if (act[k]) {
                    v[k] = __ldg(values + st[k] + lane);
                    c[k] = __ldg(col_idx + st[k] + lane);
                }
            }
#pragma unroll
            for (int k = 0; k < kUnroll; ++k)
                if (act[k]) acc[k] = v[k] * __ldg(x + c[k]);
        }

#pragma unroll
        for (int k = 0; k < kUnroll; ++k) {  // long rows: stride 32 across the row
            if (len[k] > 32) {
                const int end = st[k] + len[k];
                float s = 0.0f;
                for (int e = st[k] + lane; e < end; e += 32)
                    s = fmaf(__ldg(values + e), __ldg(x + __ldg(col_idx + e)), s);
                acc[k] = s;
            }
        }

#pragma unroll
        for (int k = 0; k < kUnroll; ++k) {
            const int r = r0 + k;
            if (r < rows) {
                const float s = warp_reduce_add(acc[k]);
                if (lane == 0) y[r] = s;
            }
        }
    }
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    (void)cols;
    (void)nnz;
    static int s_sm = 0, s_bps = 0;
    if (s_sm == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&s_sm, cudaDevAttrMultiProcessorCount, dev);
        if (s_sm <= 0) s_sm = 132;
        int nb = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, spmv_kernel, kThreads, 0) != cudaSuccess || nb < 1)
            nb = 4;
        s_bps = nb;
    }
    const long long warps_needed = ((long long)rows + kUnroll - 1) / kUnroll;
    const int warps_per_block = kThreads / 32;
    long long blocks_needed = (warps_needed + warps_per_block - 1) / warps_per_block;
    const long long blocks_cap = (long long)s_sm * s_bps;
    int blocks = (int)(blocks_needed < blocks_cap ? blocks_needed : blocks_cap);
    if (blocks < 1) blocks = 1;
    spmv_kernel<<<blocks, kThreads, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
}
