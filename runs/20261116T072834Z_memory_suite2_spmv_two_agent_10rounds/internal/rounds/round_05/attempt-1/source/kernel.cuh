// CSR SpMV (float32). Round 5 = round 4 + the exposed-load-latency fix.
//  * Both row paths now software-pipeline the matrix stream: two int4/float4 chunks stay
//    resident while the third is fetched, so the col_idx/values load of the next chunk
//    overlaps the 8 random x gathers of the current one (~12 independent memory ops per
//    lane instead of 8 with an exposed metadata latency between chunks).
//  * Scalar prologue / tail loops are 2-way unrolled (two gathers in flight).
//  * Kept from round 4: 16 B matrix loads, warp-cooperative long rows (512 B coalesced
//    requests, 5-shuffle reduction), one lane per short row, persisting L2 window on x.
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

// Short row, one lane. Scalar head to 16 B alignment, then a 3-deep pipelined int4/float4
// chunk stream (gather chunk k while chunks k+1/k+2 are in flight), scalar tail.
__device__ __forceinline__ float row_short(const int* __restrict__ col_idx,
                                           const float* __restrict__ values,
                                           const float* __restrict__ x,
                                           int s, int n, bool vec_ok) {
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    int i = 0;
    if (vec_ok) {
        const int lead = (int)((4u - ((unsigned)s & 3u)) & 3u);
        const int he = (lead < n) ? lead : n;
        for (; i + 2 <= he; i += 2) {                 // 2 independent gathers in the head
            const float x0 = x[col_idx[s + i]];
            const float x1 = x[col_idx[s + i + 1]];
            a0 += values[s + i] * x0;
            a1 += values[s + i + 1] * x1;
        }
        for (; i < he; ++i) a0 += values[s + i] * x[col_idx[s + i]];

        const int nch = (n - i) >> 2;                 // 4-element chunks, s+i is 4-aligned
        if (nch > 0) {
            const int4* __restrict__ ci4 = reinterpret_cast<const int4*>(col_idx) + ((s + i) >> 2);
            const float4* __restrict__ v4 = reinterpret_cast<const float4*>(values) + ((s + i) >> 2);
            int4 c0 = ci4[0], c1 = c0;
            float4 w0 = v4[0], w1 = w0;
            if (nch > 1) { c1 = ci4[1]; w1 = v4[1]; }
#pragma unroll 2
            for (int k = 2; k < nch; ++k) {           // prefetch k, gather k-2
                const int4 c2 = ci4[k];
                const float4 w2 = v4[k];
                a0 += w0.x * x[c0.x];
                a1 += w0.y * x[c0.y];
                a2 += w0.z * x[c0.z];
                a3 += w0.w * x[c0.w];
                c0 = c1; w0 = w1;
                c1 = c2; w1 = w2;
            }
            a0 += w0.x * x[c0.x];
            a1 += w0.y * x[c0.y];
            a2 += w0.z * x[c0.z];
            a3 += w0.w * x[c0.w];
            if (nch > 1) {
                a0 += w1.x * x[c1.x];
                a1 += w1.y * x[c1.y];
                a2 += w1.z * x[c1.z];
                a3 += w1.w * x[c1.w];
            }
            i += nch * 4;
        }
    }
    for (; i + 2 <= n; i += 2) {                      // scalar tail (<= 3 elements)
        const float x0 = x[col_idx[s + i]];
        const float x1 = x[col_idx[s + i + 1]];
        a0 += values[s + i] * x0;
        a1 += values[s + i + 1] * x1;
    }
    for (; i < n; ++i) a0 += values[s + i] * x[col_idx[s + i]];
    a0 += a1;
    a2 += a3;
    return a0 + a2;
}

// Long row, whole warp: lane-strided 16 B loads (512 B coalesced per request) with the same
// 3-deep prefetch pipeline, 8 gathers in flight, warp reduction; result valid in lane 0.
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
        const int nch = (n - p) >> 7;                 // 128 elements per chunk (32 lanes x int4)
        if (nch > 0) {
            const int4* __restrict__ ci4 = reinterpret_cast<const int4*>(col_idx) + ((s + p) >> 2);
            const float4* __restrict__ v4 = reinterpret_cast<const float4*>(values) + ((s + p) >> 2);
            int4 c0 = ci4[lane], c1 = c0;
            float4 w0 = v4[lane], w1 = w0;
            if (nch > 1) { c1 = ci4[32 + lane]; w1 = v4[32 + lane]; }
#pragma unroll 2
            for (int k = 2; k < nch; ++k) {           // prefetch chunk k, gather chunk k-2
                const int4 c2 = ci4[k * 32 + lane];
                const float4 w2 = v4[k * 32 + lane];
                a0 += w0.x * x[c0.x];
                a1 += w0.y * x[c0.y];
                a2 += w0.z * x[c0.z];
                a3 += w0.w * x[c0.w];
                c0 = c1; w0 = w1;
                c1 = c2; w1 = w2;
            }
            a0 += w0.x * x[c0.x];
            a1 += w0.y * x[c0.y];
            a2 += w0.z * x[c0.z];
            a3 += w0.w * x[c0.w];
            if (nch > 1) {
                a0 += w1.x * x[c1.x];
                a1 += w1.y * x[c1.y];
                a2 += w1.z * x[c1.z];
                a3 += w1.w * x[c1.w];
            }
            p += nch * 128;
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
