// CSR SpMV (float32), one lane per row inside a 32-row warp window.
// Round 2 changes vs the seed:
//  * exposed load latency: the row loop is 4-way software pipelined (4 col_idx + 4 values
//    loads issued before the x gathers, 4 independent accumulators) so a lane keeps ~4
//    independent loads in flight instead of one dependent chain.
//  * rows longer than 32 nnz are handed to the whole warp (lane-strided, 4-way unrolled,
//    warp reduction), so one 64K-nnz row can no longer pin a single lane (and its warp)
//    for the whole kernel -- the skewed power-law tail is what stalls the seed.
//  * missing reuse: the only reuse in SpMV is x (nnz/cols ~ 8 reads per x element). A
//    per-launch L2 access-policy window with a persisting set-aside keeps x resident so the
//    random gathers hit L2 instead of DRAM, while the 1.1 GB matrix stream is streaming.
#pragma once
#include <cuda_runtime.h>

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 11080)
#define SPVM_LAUNCH_EX 1
#else
#define SPVM_LAUNCH_EX 0
#endif

namespace spmv_detail {

constexpr int kThreads = 256;
constexpr int kWarpsPerBlock = kThreads / 32;
constexpr int kShortRow = 32;   // longer rows are processed by a whole warp

// One row, one lane: 4 independent col_idx/values loads, then 4 independent gathers.
__device__ __forceinline__ float row_short(const int* __restrict__ col_idx, const float* __restrict__ values,
                                           const float* __restrict__ x, int s, int n) {
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const int c0 = col_idx[s + i];
        const int c1 = col_idx[s + i + 1];
        const int c2 = col_idx[s + i + 2];
        const int c3 = col_idx[s + i + 3];
        const float v0 = values[s + i];
        const float v1 = values[s + i + 1];
        const float v2 = values[s + i + 2];
        const float v3 = values[s + i + 3];
        a0 += v0 * x[c0];
        a1 += v1 * x[c1];
        a2 += v2 * x[c2];
        a3 += v3 * x[c3];
    }
    for (; i < n; ++i) a0 += values[s + i] * x[col_idx[s + i]];
    return (a0 + a1) + (a2 + a3);
}

// One long row, whole warp: lane-strided (128 B coalesced requests), 4 in flight, warp reduce.
__device__ __forceinline__ float row_long(const int* __restrict__ col_idx, const float* __restrict__ values,
                                          const float* __restrict__ x, int s, int n, int lane) {
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    int i = lane;
    for (; i + 96 < n; i += 128) {
        const int c0 = col_idx[s + i];
        const int c1 = col_idx[s + i + 32];
        const int c2 = col_idx[s + i + 64];
        const int c3 = col_idx[s + i + 96];
        a0 += values[s + i] * x[c0];
        a1 += values[s + i + 32] * x[c1];
        a2 += values[s + i + 64] * x[c2];
        a3 += values[s + i + 96] * x[c3];
    }
    for (; i < n; i += 32) a0 += values[s + i] * x[col_idx[s + i]];
    a0 += a1; a0 += a2; a0 += a3;
    a0 += __shfl_down_sync(0xffffffffu, a0, 16);
    a0 += __shfl_down_sync(0xffffffffu, a0, 8);
    a0 += __shfl_down_sync(0xffffffffu, a0, 4);
    a0 += __shfl_down_sync(0xffffffffu, a0, 2);
    a0 += __shfl_down_sync(0xffffffffu, a0, 1);
    return a0;   // valid in lane 0
}

}  // namespace spmv_detail

__global__ void __launch_bounds__(spmv_detail::kThreads, 5)
spmv_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
            const float* __restrict__ values, const float* __restrict__ x, float* __restrict__ y, int rows) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const long long wcount = ((long long)rows + 31) >> 5;   // 32-row windows
    long long w = (long long)blockIdx.x * spmv_detail::kWarpsPerBlock + wid;
    const long long wstep = (long long)gridDim.x * spmv_detail::kWarpsPerBlock;
    for (; w < wcount; w += wstep) {
        const long long base = w << 5;
        const int r = (int)(base + (long long)lane);
        int s = 0, n = 0;
        if (r < rows) {
            s = row_ptr[r];
            n = row_ptr[r + 1] - s;
        }
        const bool lng = (r < rows) && (n > spmv_detail::kShortRow);
        if (r < rows && !lng) {
            y[r] = spmv_detail::row_short(col_idx, values, x, s, n);   // empty rows -> y[r] = 0
        }
        unsigned mask = __ballot_sync(0xffffffffu, lng);
        while (mask) {
            const int src = __ffs(mask) - 1;
            mask &= mask - 1;
            const int ss = __shfl_sync(0xffffffffu, s, src);
            const int nn = __shfl_sync(0xffffffffu, n, src);
            const float acc = spmv_detail::row_long(col_idx, values, x, ss, nn, lane);
            if (lane == 0) y[(int)(base + (long long)src)] = acc;
        }
    }
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    (void)nnz;
    if (rows <= 0) return;
    const long long windows = ((long long)rows + 31) >> 5;
    long long need = (windows + spmv_detail::kWarpsPerBlock - 1) / spmv_detail::kWarpsPerBlock;
    if (need < 1) need = 1;
    if (need > 0x3fffffffLL) need = 0x3fffffffLL;
    const int grid = (int)need;
    const int threads = spmv_detail::kThreads;

    // One-time probe: persisting L2 set-aside is required for the access-policy window to bite.
    static int l2_win_max = -1;
    static int l2_persist_max = 0;
    if (l2_win_max < 0) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
        int v = 0;
        l2_win_max = (cudaDeviceGetAttribute(&v, cudaDevAttrMaxAccessPolicyWindowSize, dev) == cudaSuccess) ? v : 0;
        v = 0;
        l2_persist_max = (cudaDeviceGetAttribute(&v, cudaDevAttrMaxPersistingL2CacheSize, dev) == cudaSuccess) ? v : 0;
        if (l2_persist_max > 0) {
            if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, (size_t)l2_persist_max) != cudaSuccess)
                (void)cudaGetLastError();
        }
    }

    size_t win = (cols > 0) ? (size_t)cols * sizeof(float) : (size_t)0;
    if (l2_win_max > 0 && win > (size_t)l2_win_max) win = (size_t)l2_win_max;
    bool launched = false;

#if SPVM_LAUNCH_EX
    if (win > 0 && l2_persist_max > 0) {
        double hit = (double)l2_persist_max / (double)win;
        if (hit > 1.0) hit = 1.0;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeAccessPolicyWindow;
        attr[0].val.accessPolicyWindow.base_ptr = const_cast<float*>(x);
        attr[0].val.accessPolicyWindow.num_bytes = win;
        attr[0].val.accessPolicyWindow.hitRatio = (float)hit;
        attr[0].val.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr[0].val.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3((unsigned)grid, 1, 1);
        cfg.blockDim = dim3((unsigned)threads, 1, 1);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = stream;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        launched = (cudaLaunchKernelEx(&cfg, spmv_kernel, row_ptr, col_idx, values, x, y, rows) == cudaSuccess);
        if (!launched) (void)cudaGetLastError();
    }
#endif
    if (!launched)
        spmv_kernel<<<grid, threads, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
}
