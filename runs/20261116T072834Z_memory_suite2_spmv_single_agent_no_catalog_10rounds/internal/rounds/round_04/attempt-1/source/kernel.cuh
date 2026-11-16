// Warp-per-row CSR SpMV, 8 rows in flight per warp, with x pinned in L2.
// values/col_idx are read with coalesced 32-lane rounds, row_ptr is fetched once per batch and
// prefetched one iteration ahead, row sums leave as packed float4 stores. The dense vector x is
// marked persisting in L2 so the 136M random gathers hit L2 and DRAM only sees sequential streams.
#pragma once
#include <cuda_runtime.h>

namespace {
constexpr int kThreads = 256;
constexpr int kBatch = 8;

__device__ __forceinline__ float warp_reduce32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}
}  // namespace

__global__ void __launch_bounds__(kThreads, 3) spmv_kernel(const int* __restrict__ row_ptr,
                                                           const int* __restrict__ col_idx,
                                                           const float* __restrict__ values,
                                                           const float* __restrict__ x,
                                                           float* __restrict__ y, int rows) {
    const int lane = threadIdx.x & 31;
    const int nwarps = (gridDim.x * kThreads) >> 5;
    const int warp = (blockIdx.x * kThreads + threadIdx.x) >> 5;
    const int stride = nwarps * kBatch;
    const bool y4 = ((reinterpret_cast<unsigned long long>(y) & 15ull) == 0ull);

    int r0 = warp * kBatch;
    int rp = 0;
    if (r0 < rows && lane <= kBatch && r0 + lane <= rows) rp = __ldg(row_ptr + r0 + lane);

    for (; r0 < rows; r0 += stride) {
        const int rn = r0 + stride;  // prefetch next batch's row_ptr
        int rpn = 0;
        if (rn < rows && lane <= kBatch && rn + lane <= rows) rpn = __ldg(row_ptr + rn + lane);

        int st[kBatch], len[kBatch];
#pragma unroll
        for (int k = 0; k < kBatch; ++k) {
            const int s = __shfl_sync(0xffffffffu, rp, k);
            const int e = __shfl_sync(0xffffffffu, rp, k + 1);
            st[k] = s;
            len[k] = (r0 + k < rows) ? (e - s) : 0;
        }

        float v[kBatch], acc[kBatch];
        int c[kBatch];
#pragma unroll
        for (int k = 0; k < kBatch; ++k) {
            acc[k] = 0.0f;
            if (lane < len[k] && len[k] <= 32) {  // issue all short-row loads back to back
                v[k] = __ldg(values + st[k] + lane);
                c[k] = __ldg(col_idx + st[k] + lane);
            }
        }
#pragma unroll
        for (int k = 0; k < kBatch; ++k)
            if (lane < len[k] && len[k] <= 32) acc[k] = v[k] * __ldg(x + c[k]);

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

#pragma unroll
        for (int k = 0; k < kBatch; ++k) acc[k] = warp_reduce32(acc[k]);

        if (lane == 0) {
#pragma unroll
            for (int k = 0; k < kBatch; k += 4) {
                if (y4 && r0 + k + 4 <= rows) {
                    *reinterpret_cast<float4*>(y + r0 + k) =
                        make_float4(acc[k], acc[k + 1], acc[k + 2], acc[k + 3]);
                } else {
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        if (r0 + k + j < rows) y[r0 + k + j] = acc[k + j];
                }
            }
        }
        rp = rpn;
    }
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    (void)nnz;
    static int s_sm = 0, s_bps = 0, s_maxwin = 0;
    static const float* s_x = nullptr;
    static size_t s_xbytes = 0;
    if (s_sm == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&s_sm, cudaDevAttrMultiProcessorCount, dev);
        if (s_sm <= 0) s_sm = 132;
        int nb = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, spmv_kernel, kThreads, 0) != cudaSuccess || nb < 1)
            nb = 3;
        s_bps = nb;
        cudaFuncSetAttribute(spmv_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 0);
        int maxpersist = 0, maxwin = 0;
        cudaDeviceGetAttribute(&maxpersist, cudaDevAttrMaxPersistingL2CacheSize, dev);
        cudaDeviceGetAttribute(&maxwin, cudaDevAttrMaxAccessPolicyWindowSize, dev);
        if (maxpersist > 0 && maxwin > 0) {
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, (size_t)maxpersist);
            s_maxwin = maxwin;
        }
    }

    // Pin the dense vector in L2 (it is re-read ~8x on average, from random columns).
    const size_t xbytes = (size_t)cols * sizeof(float);
    if (s_maxwin > 0 && xbytes >= (4u << 20) && (x != s_x || xbytes != s_xbytes)) {
        cudaStreamAttrValue av;
        av.accessPolicyWindow.base_ptr = const_cast<float*>(x);
        av.accessPolicyWindow.num_bytes = xbytes < (size_t)s_maxwin ? xbytes : (size_t)s_maxwin;
        av.accessPolicyWindow.hitRatio = 1.0f;
        av.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        av.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &av) == cudaSuccess) {
            s_x = x;
            s_xbytes = xbytes;
        } else {
            s_maxwin = 0;
        }
    }

    const long long warps_needed = ((long long)rows + kBatch - 1) / kBatch;
    const int warps_per_block = kThreads / 32;
    long long blocks_needed = (warps_needed + warps_per_block - 1) / warps_per_block;
    const long long blocks_cap = (long long)s_sm * s_bps;
    int blocks = (int)(blocks_needed < blocks_cap ? blocks_needed : blocks_cap);
    if (blocks < 1) blocks = 1;
    spmv_kernel<<<blocks, kThreads, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
}
