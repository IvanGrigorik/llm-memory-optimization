// CSR SpMV (float32), round 7: round 6 rebuilt around the two selected strategies.
//  * uncoalesced access: rows of 33..127 nnz (about a quarter of the nnz under the
//    power-law row lengths) previously fell through to 4 B scalar loads because a full
//    128-element warp chunk did not fit. They now use one predicated int4/float4 chunk:
//    16 B per lane, one 512 B coalesced request per warp instead of four 128 B ones.
//  * exposed load latency: the block-wide long-row work list, its privatised shared
//    atomicAdd and its three __syncthreads per batch are gone. Long rows are drained by
//    the owning warp only (ballot + shuffle), so no warp ever waits for another and each
//    warp runs ahead across its windows. Both row paths keep whole chunks resident while
//    the next chunk is prefetched (8 gathers in flight for short rows, 12 for warp rows).
//  * kept from rounds 6/4: 16 B matrix loads, one lane per short row, 32-row windows,
//    __launch_bounds__(256,4) and the persisting L2 window on x (only reuse in the kernel).
#pragma once
#include <cuda_runtime.h>

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 11080)
#define SPVM_LAUNCH_EX 1
#else
#define SPVM_LAUNCH_EX 0
#endif

namespace spmv_detail {

constexpr int kThreads = 256;
constexpr int kWarpsPerBlock = kThreads / 32;   // 8
constexpr int kLong = 32;                       // rows longer than this leave the lane-per-row path

// Four independent random gathers of one 16 B matrix chunk.
__device__ __forceinline__ void gather4(const int4 c, const float4 w, const float* __restrict__ x,
                                        float& a0, float& a1, float& a2, float& a3) {
    a0 += w.x * x[c.x];
    a1 += w.y * x[c.y];
    a2 += w.z * x[c.z];
    a3 += w.w * x[c.w];
}

// Short row, one lane per row: <=3 element predicated head, 16 B int4/float4 chunk stream
// with two chunks resident (8 gathers in flight) while chunk k+1 is prefetched, then a
// <=3 element predicated tail. Straight line, no variable-trip loop before the chunks.
__device__ __forceinline__ float row_short(const int* __restrict__ col_idx,
                                           const float* __restrict__ values,
                                           const float* __restrict__ x,
                                           int s, int n, bool vec_ok) {
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    int i = 0;
    if (vec_ok) {
        const int lead = (int)((4u - ((unsigned)s & 3u)) & 3u);
        const int he = (lead < n) ? lead : n;
#pragma unroll
        for (int k = 0; k < 3; ++k)                 // <= 3 independent gathers, straight line
            if (k < he) a0 += values[s + k] * x[col_idx[s + k]];
        i = he;
        const int nch = (n - he) >> 2;              // s + he is 4-element aligned
        if (nch > 0) {
            const int4* __restrict__ ci4 = reinterpret_cast<const int4*>(col_idx) + ((s + he) >> 2);
            const float4* __restrict__ v4 = reinterpret_cast<const float4*>(values) + ((s + he) >> 2);
            int4 c0 = ci4[0], c1 = c0;
            float4 w0 = v4[0], w1 = w0;
            if (nch > 1) { c1 = ci4[1]; w1 = v4[1]; }
#pragma unroll 2
            for (int k = 2; k < nch; ++k) {         // prefetch chunk k, gather chunk k-2
                const int4 c2 = ci4[k];
                const float4 w2 = v4[k];
                gather4(c0, w0, x, a0, a1, a2, a3);
                c0 = c1; w0 = w1;
                c1 = c2; w1 = w2;
            }
            gather4(c0, w0, x, a0, a1, a2, a3);
            if (nch > 1) gather4(c1, w1, x, a0, a1, a2, a3);
            i = he + (nch << 2);
        }
    }
#pragma unroll
    for (int k = 0; k < 3; ++k)                     // unrolled predicated tail
        if (i + k < n) a0 += values[s + i + k] * x[col_idx[s + i + k]];
    for (i += 3; i < n; ++i) a0 += values[s + i] * x[col_idx[s + i]];   // scalar fallback path
    a0 += a1;
    a2 += a3;
    return a0 + a2;
}

// One row, whole warp: lane-strided 16 B loads (512 B coalesced per request), three chunks
// resident (12 gathers in flight), plus one predicated 16 B chunk for the <=124 element
// remainder so rows of 33..127 nnz stay vectorised. Result valid in lane 0.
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
        const int4* __restrict__ ci4 = reinterpret_cast<const int4*>(col_idx) + ((s + he) >> 2);
        const float4* __restrict__ v4 = reinterpret_cast<const float4*>(values) + ((s + he) >> 2);
        const int nch = (n - he) >> 7;               // 128 elements per chunk (32 lanes x int4)
        if (nch > 0) {
            int4 c0 = ci4[lane], c1 = c0, c2 = c0;
            float4 w0 = v4[lane], w1 = w0, w2 = w0;
            if (nch > 1) { c1 = ci4[32 + lane]; w1 = v4[32 + lane]; }
            if (nch > 2) { c2 = ci4[64 + lane]; w2 = v4[64 + lane]; }
#pragma unroll 2
            for (int k = 3; k < nch; ++k) {          // prefetch chunk k, gather chunk k-3
                const int4 c3 = ci4[k * 32 + lane];
                const float4 w3 = v4[k * 32 + lane];
                gather4(c0, w0, x, a0, a1, a2, a3);
                c0 = c1; w0 = w1;
                c1 = c2; w1 = w2;
                c2 = c3; w2 = w3;
            }
            gather4(c0, w0, x, a0, a1, a2, a3);
            if (nch > 1) gather4(c1, w1, x, a0, a1, a2, a3);
            if (nch > 2) gather4(c2, w2, x, a0, a1, a2, a3);
            p += nch << 7;
        }
        const int ngrp = (n - p) >> 2;               // <= 31 groups: one predicated chunk
        if (ngrp > 0) {
            const int r = (p - he) >> 2;             // chunk offset inside this row
            if (lane < ngrp) {
                const int4 c = ci4[r + lane];
                const float4 w = v4[r + lane];
                gather4(c, w, x, a0, a1, a2, a3);
            }
            p += ngrp << 2;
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
    using namespace spmv_detail;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const bool vec_ok = ((((size_t)col_idx | (size_t)values) & 15u) == 0u);
    const long long wcount = ((long long)rows + 31) >> 5;                        // 32-row windows
    long long w = (long long)blockIdx.x * kWarpsPerBlock + wid;                  // one window per warp
    const long long wstep = (long long)gridDim.x * kWarpsPerBlock;

    for (; w < wcount; w += wstep) {
        const long long base = w << 5;
        const int r = (int)(base + (long long)lane);
        int s = 0, n = 0;
        if (r < rows) {
            s = row_ptr[r];
            n = row_ptr[r + 1] - s;
        }
        const bool lng = (r < rows) && (n > kLong);
        if (r < rows && !lng) y[r] = row_short(col_idx, values, x, s, n, vec_ok);   // empty -> 0
        // No block barrier: the owning warp drains its own long rows and runs ahead.
        unsigned mask = __ballot_sync(0xffffffffu, lng);
        while (mask) {
            const int src = __ffs(mask) - 1;
            mask &= mask - 1;
            const int ss = __shfl_sync(0xffffffffu, s, src);
            const int nn = __shfl_sync(0xffffffffu, n, src);
            const float acc = row_long(col_idx, values, x, ss, nn, lane, vec_ok);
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
