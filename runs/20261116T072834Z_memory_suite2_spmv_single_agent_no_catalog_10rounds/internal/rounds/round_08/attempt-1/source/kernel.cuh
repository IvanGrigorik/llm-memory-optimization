// Warp-per-row CSR SpMV, 8 rows in flight per warp, block-linear grid (4 consecutive batches per
// block), x pinned in L2 and warmed with a linear prefetch pass so the 136M random gathers are
// L2 hits instead of scattered DRAM page opens.
#pragma once
#include <cuda_runtime.h>

namespace {
constexpr int kThreads = 256;
constexpr int kBatch = 8;    // rows per warp per iteration
constexpr int kGroups = 4;   // consecutive batches handled by one block

__device__ __forceinline__ float warp_reduce32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}
}  // namespace

// Linear warm of the dense vector into L2 (marked persisting by the stream access-policy window).
// The compare keeps the loads alive; the store never fires.
__global__ void spmv_prefetch_kernel(const float* __restrict__ x, int n, float* __restrict__ sink) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    float acc = 0.0f;
    for (; i < n; i += stride) acc += __ldg(x + i);
    if (acc == 1.2345678e30f) *sink = acc;
}

__global__ void __launch_bounds__(kThreads, 4) spmv_kernel(const int* __restrict__ row_ptr,
                                                           const int* __restrict__ col_idx,
                                                           const float* __restrict__ values,
                                                           const float* __restrict__ x,
                                                           float* __restrict__ y, int rows) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int batchStride = (kThreads / 32) * kBatch;           // 64 rows
    const int rowsPerBlock = batchStride * kGroups;             // 256 rows
    const int base = blockIdx.x * rowsPerBlock;
    const int rEnd = (base > rows - rowsPerBlock) ? rows : base + rowsPerBlock;
    const bool y4 = ((reinterpret_cast<unsigned long long>(y) & 15ull) == 0ull);

    int r0 = base + warp * kBatch;
    int rp = 0;
    if (r0 < rEnd && lane <= kBatch && r0 + lane <= rows) rp = __ldg(row_ptr + r0 + lane);

    for (; r0 < rEnd; r0 += batchStride) {
        const int rn = r0 + batchStride;  // prefetch next batch's row_ptr
        int rpn = 0;
        if (rn < rEnd && lane <= kBatch && rn + lane <= rows) rpn = __ldg(row_ptr + rn + lane);

        int st[kBatch], len[kBatch];
#pragma unroll
        for (int k = 0; k < kBatch; ++k) {
            const int s = __shfl_sync(0xffffffffu, rp, k);
            const int e = __shfl_sync(0xffffffffu, rp, k + 1);
            st[k] = s;
            len[k] = (r0 + k < rows) ? (e - s) : 0;
        }

        // phase 1: only the column indices stay live across the wait
        int c[kBatch];
        float acc[kBatch];
#pragma unroll
        for (int k = 0; k < kBatch; ++k) {
            acc[k] = 0.0f;
            if (lane < len[k] && len[k] <= 32) c[k] = __ldg(col_idx + st[k] + lane);
        }
        // phase 2: values load fused into the gather
#pragma unroll
        for (int k = 0; k < kBatch; ++k)
            if (lane < len[k] && len[k] <= 32)
                acc[k] = __ldg(values + st[k] + lane) * __ldg(x + c[k]);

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
    static int s_sm = 0, s_maxwin = 0;
    static const float* s_x = nullptr;
    static size_t s_xbytes = 0;
    if (s_sm == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&s_sm, cudaDevAttrMultiProcessorCount, dev);
        if (s_sm <= 0) s_sm = 132;
        cudaFuncSetAttribute(spmv_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 0);
        int maxpersist = 0, maxwin = 0;
        cudaDeviceGetAttribute(&maxpersist, cudaDevAttrMaxPersistingL2CacheSize, dev);
        cudaDeviceGetAttribute(&maxwin, cudaDevAttrMaxAccessPolicyWindowSize, dev);
        if (maxpersist > 0 && maxwin > 0) {
            cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, (size_t)maxpersist);
            s_maxwin = maxwin;
        }
    }

    // Pin the dense vector in L2 (re-read ~8x on average from random columns).
    const size_t xbytes = (size_t)cols * sizeof(float);
    bool pinned = false;
    if (s_maxwin > 0 && xbytes >= (4u << 20)) {
        if (x != s_x || xbytes != s_xbytes) {
            cudaStreamAttrValue av;
            av.accessPolicyWindow.base_ptr = const_cast<float*>(x);
            av.accessPolicyWindow.num_bytes = xbytes < (size_t)s_maxwin ? xbytes : (size_t)s_maxwin;
            av.accessPolicyWindow.hitRatio = 1.0f;
            av.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
            av.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
            if (cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &av) == cudaSuccess) {
                s_x = x;
                s_xbytes = xbytes;
                pinned = true;
            } else {
                s_maxwin = 0;
            }
        } else {
            pinned = true;
        }
    }

    // Warm x into L2 with one sequential pass so the random gathers never open a DRAM page.
    if (pinned) {
        int pblocks = s_sm * 8;
        spmv_prefetch_kernel<<<pblocks, kThreads, 0, stream>>>(x, cols, y);
    }

    const long long rows_per_block = (long long)(kThreads / 32) * kBatch * kGroups;
    long long blocks_needed = ((long long)rows + rows_per_block - 1) / rows_per_block;
    int blocks = (int)(blocks_needed < 1 ? 1 : blocks_needed);
    spmv_kernel<<<blocks, kThreads, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
}
