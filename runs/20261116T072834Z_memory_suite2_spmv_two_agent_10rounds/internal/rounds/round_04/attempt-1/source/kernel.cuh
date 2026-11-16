// CSR SpMV (float32). Rebuild of round 2 with the selected strategies.
//  * unvectorized loads: matrix reads are 16 B per lane (int4 col_idx + float4 values)
//    after a <=3 element scalar prologue that reaches 16 B alignment; scalar tails close
//    each row, so nothing is skipped or re-read.
//  * uncoalesced access: rows with more than kLong nnz are walked by the whole warp
//    lane-strided with 16 B loads (512 B coalesced requests) instead of one lane chasing
//    32 scattered sectors; short rows keep one lane per row but now touch each sector once
//    with a 16 B load instead of 8 scalar loads.
//  * round 2's persisting L2 access-policy window on x is kept: the ~136M random gathers
//    must hit L2, that is the only reuse in this SpMV.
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
constexpr int kLong = 32;   // rows longer than this are processed by a whole warp

// Short row, one lane: scalar head to 16 B alignment, int4/float4 body (2x unrolled for
// 8 independent gathers), scalar tail.
__device__ __forceinline__ float row_short(const int* __restrict__ col_idx,
                                           const float* __restrict__ values,
                                           const float* __restrict__ x,
                                           int s, int n, bool vec_ok) {
    float a0 = 0.f, a1 = 0.f;
    int i = 0;
    if (vec_ok) {
        const int lead = (int)((4u - ((unsigned)s & 3u)) & 3u);
        const int he = (lead < n) ? lead : n;
        for (; i < he; ++i) a0 += values[s + i] * x[col_idx[s + i]];
        const int4* __restrict__ ci4 = reinterpret_cast<const int4*>(col_idx);
        const float4* __restrict__ v4 = reinterpret_cast<const float4*>(values);
        for (; i + 8 <= n; i += 8) {
            const int q = (s + i) >> 2;
            const int4 c0 = ci4[q];
            const int4 c1 = ci4[q + 1];
            const float4 v0 = v4[q];
            const float4 v1 = v4[q + 1];
            a0 += v0.x * x[c0.x];
            a1 += v0.y * x[c0.y];
            a0 += v0.z * x[c0.z];
            a1 += v0.w * x[c0.w];
            a0 += v1.x * x[c1.x];
            a1 += v1.y * x[c1.y];
            a0 += v1.z * x[c1.z];
            a1 += v1.w * x[c1.w];
        }
        for (; i + 4 <= n; i += 4) {
            const int q = (s + i) >> 2;
            const int4 c = ci4[q];
            const float4 v = v4[q];
            a0 += v.x * x[c.x];
            a1 += v.y * x[c.y];
            a0 += v.z * x[c.z];
            a1 += v.w * x[c.w];
        }
    }
    for (; i < n; ++i) a0 += values[s + i] * x[col_idx[s + i]];
    return a0 + a1;
}

// Long row, whole warp: lane-strided 16 B loads (coalesced 512 B per request), 8 gathers
// in flight, warp reduction; result valid in lane 0.
__device__ __forceinline__ float row_long(const int* __restrict__ col_idx,
                                          const float* __restrict__ values,
                                          const float* __restrict__ x,
                                          int s, int n, int lane, bool vec_ok) {
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    int p = 0;
    if (vec_ok) {
        const int lead = (int)((4u - ((unsigned)s & 3u)) & 3u);
        const int he = (lead < n) ? lead : n;
        if (lane < he) a0 += values[s + lane] * x[col_idx[s + lane]];
        p = he;
        const int4* __restrict__ ci4 = reinterpret_cast<const int4*>(col_idx);
        const float4* __restrict__ v4 = reinterpret_cast<const float4*>(values);
        for (; p + 256 <= n; p += 256) {
            const int q = (s + p) >> 2;
            const int4 c0 = ci4[q + lane];
            const int4 c1 = ci4[q + 32 + lane];
            const float4 v0 = v4[q + lane];
            const float4 v1 = v4[q + 32 + lane];
            a0 += v0.x * x[c0.x];
            a1 += v0.y * x[c0.y];
            a2 += v0.z * x[c0.z];
            a3 += v0.w * x[c0.w];
            a0 += v1.x * x[c1.x];
            a1 += v1.y * x[c1.y];
            a2 += v1.z * x[c1.z];
            a3 += v1.w * x[c1.w];
        }
        for (; p + 128 <= n; p += 128) {
            const int q = (s + p) >> 2;
            const int4 c0 = ci4[q + lane];
            const float4 v0 = v4[q + lane];
            a0 += v0.x * x[c0.x];
            a1 += v0.y * x[c0.y];
            a2 += v0.z * x[c0.z];
            a3 += v0.w * x[c0.w];
        }
    }
    for (int e = p + lane; e < n; e += 32) a0 += values[s + e] * x[col_idx[s + e]];
    a0 += a1;
    a2 += a3;
    a0 += a2;
    a0 += __shfl_down_sync(0xffffffffu, a0, 16);
    a0 += __shfl_down_sync(0xffffffffu, a0, 8);
    a0 += __shfl_down_sync(0xffffffffu, a0, 4);
    a0 += __shfl_down_sync(0xffffffffu, a0, 2);
    a0 += __shfl_down_sync(0xffffffffu, a0, 1);
    return a0;   // valid in lane 0
}

}  // namespace spmv_detail

__global__ void __launch_bounds__(spmv_detail::kThreads, 4)
spmv_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
            const float* __restrict__ values, const float* __restrict__ x,
            float* __restrict__ y, int rows) {
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const bool vec_ok = ((((size_t)col_idx | (size_t)values) & 15u) == 0u);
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
        const bool lng = (r < rows) && (n > spmv_detail::kLong);
        if (r < rows && !lng)
            y[r] = spmv_detail::row_short(col_idx, values, x, s, n, vec_ok);   // empty -> 0
        unsigned mask = __ballot_sync(0xffffffffu, lng);
        while (mask) {
            const int src = __ffs(mask) - 1;
            mask &= mask - 1;
            const int ss = __shfl_sync(0xffffffffu, s, src);
            const int nn = __shfl_sync(0xffffffffu, n, src);
            const float acc = spmv_detail::row_long(col_idx, values, x, ss, nn, lane, vec_ok);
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

    // One-time probe: the persisting L2 set-aside is required for the access-policy window.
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
