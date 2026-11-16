// Warp-per-row CSR SpMV. A warp owns 4 consecutive rows: values/col_idx are read with fully
// coalesced 32-lane rounds, row_ptr is fetched once per batch, and the 4 row sums leave as one
// float4 store. Register budget raised so the per-row state stays in registers (no local spills).
#pragma once
#include <cuda_runtime.h>

namespace {
constexpr int kThreads = 256;
constexpr int kBatch = 4;

// Reduce the partial sums held in lanes [0, n); n is warp-uniform so no divergence.
__device__ __forceinline__ float warp_reduce_from(float v, int n) {
    int off = 1;
    while (off < n) off <<= 1;
    for (off >>= 1; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}
}  // namespace

__global__ void __launch_bounds__(kThreads, 4) spmv_kernel(const int* __restrict__ row_ptr,
                                                           const int* __restrict__ col_idx,
                                                           const float* __restrict__ values,
                                                           const float* __restrict__ x,
                                                           float* __restrict__ y, int rows) {
    const int lane = threadIdx.x & 31;
    const int nwarps = (gridDim.x * kThreads) >> 5;
    const int warp = (blockIdx.x * kThreads + threadIdx.x) >> 5;
    const int stride = nwarps * kBatch;
    const bool y4 = ((reinterpret_cast<unsigned long long>(y) & 15ull) == 0ull);

    for (int r0 = warp * kBatch; r0 < rows; r0 += stride) {
        // one coalesced row_ptr read for the whole batch (lanes 0..kBatch)
        int rp = 0;
        if (lane <= kBatch && r0 + lane <= rows) rp = __ldg(row_ptr + r0 + lane);

        int st[kBatch], len[kBatch], nn[kBatch];
#pragma unroll
        for (int k = 0; k < kBatch; ++k) {
            const int s = __shfl_sync(0xffffffffu, rp, k);
            const int e = __shfl_sync(0xffffffffu, rp, k + 1);
            st[k] = s;
            len[k] = (r0 + k < rows) ? (e - s) : 0;
            nn[k] = len[k] < 32 ? len[k] : 32;
        }

        float v[kBatch];
        int c[kBatch];
        bool act[kBatch];
        float acc[kBatch];
#pragma unroll
        for (int k = 0; k < kBatch; ++k) {
            acc[k] = 0.0f;
            act[k] = (len[k] <= 32) & (lane < len[k]);
        }
#pragma unroll
        for (int k = 0; k < kBatch; ++k) {  // issue all values/col_idx loads back to back
            if (act[k]) {
                v[k] = __ldg(values + st[k] + lane);
                c[k] = __ldg(col_idx + st[k] + lane);
            }
        }
#pragma unroll
        for (int k = 0; k < kBatch; ++k)  // then the dependent gathers of x
            if (act[k]) acc[k] = v[k] * __ldg(x + c[k]);

#pragma unroll
        for (int k = 0; k < kBatch; ++k) {  // long rows: stride 32 across the row
            if (len[k] > 32) {
                const int end = st[k] + len[k];
                float s = 0.0f;
                for (int e = st[k] + lane; e < end; e += 32)
                    s = fmaf(__ldg(values + e), __ldg(x + __ldg(col_idx + e)), s);
                acc[k] = s;
            }
        }

        float out[kBatch];
#pragma unroll
        for (int k = 0; k < kBatch; ++k) out[k] = warp_reduce_from(acc[k], nn[k]);

        if (lane == 0) {
            if (y4 && r0 + kBatch <= rows) {
                *reinterpret_cast<float4*>(y + r0) = make_float4(out[0], out[1], out[2], out[3]);
            } else {
#pragma unroll
                for (int k = 0; k < kBatch; ++k)
                    if (r0 + k < rows) y[r0 + k] = out[k];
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
        cudaFuncSetAttribute(spmv_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    }
    const long long warps_needed = ((long long)rows + kBatch - 1) / kBatch;
    const int warps_per_block = kThreads / 32;
    long long blocks_needed = (warps_needed + warps_per_block - 1) / warps_per_block;
    const long long blocks_cap = (long long)s_sm * s_bps;
    int blocks = (int)(blocks_needed < blocks_cap ? blocks_needed : blocks_cap);
    if (blocks < 1) blocks = 1;
    spmv_kernel<<<blocks, kThreads, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
}
