// CSR SpMV (float32), round 8 = round 6 rebuilt around the two selected strategies.
//  * missing reuse: x is the only reused data (16.7M random gathers into one 64 MB vector,
//    ~68 touches per 32 B sector), so the single-use matrix operands are now loaded
//    cache-streaming (__ldcs -> evict-first in L1/L2) and y is stored streaming (__stcs).
//    The 1.1 GB col_idx/values stream can no longer evict x, which stays resident in the
//    96 MB L2 next to the persisting access-policy window; the gathers use __ldg so they
//    take the cached read-only path.
//  * exposed load latency: row_ptr[r+1] now comes from a lane shuffle instead of a second
//    global load, and the long-row list is filled with ballot/popc (no shared atomicAdd,
//    one __syncthreads per batch instead of three); both row paths keep the 2/3-deep
//    int4/float4 prefetch (8/12 gathers in flight).
//  * kept from rounds 6/4: 16 B matrix loads, one lane per short row, 32-row warp windows,
//    block-cooperative slicing of rows above kSplit, __launch_bounds__(256,4).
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
constexpr int kLong = 32;                       // rows above this leave the lane-per-row path
constexpr int kSplit = 2048;                    // rows above this are cut across all warps
constexpr int kListPerWarp = 32;                // at most one long row per lane

// Matrix operands are read exactly once per element: cache-streaming (evict-first) keeps
// them from displacing the randomly gathered x vector, the only reused data here.
__device__ __forceinline__ int ldm(const int* __restrict__ p) { return __ldcs(p); }
__device__ __forceinline__ float ldm(const float* __restrict__ p) { return __ldcs(p); }
__device__ __forceinline__ int4 ldm(const int4* __restrict__ p) { return __ldcs(p); }
__device__ __forceinline__ float4 ldm(const float4* __restrict__ p) { return __ldcs(p); }
// The gather itself: cached read-only load so x lines are kept and shared in L1/L2.
__device__ __forceinline__ float gx(const float* __restrict__ x, int c) { return __ldg(x + c); }

// Four independent random gathers of one 16 B matrix chunk.
__device__ __forceinline__ void gather4(const int4 c, const float4 w, const float* __restrict__ x,
                                        float& a0, float& a1, float& a2, float& a3) {
    a0 += w.x * gx(x, c.x);
    a1 += w.y * gx(x, c.y);
    a2 += w.z * gx(x, c.z);
    a3 += w.w * gx(x, c.w);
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
            if (k < he) a0 += ldm(values + s + k) * gx(x, ldm(col_idx + s + k));
        i = he;
        const int nch = (n - he) >> 2;              // s + he is 4-element aligned
        if (nch > 0) {
            const int4* __restrict__ ci4 = reinterpret_cast<const int4*>(col_idx) + ((s + he) >> 2);
            const float4* __restrict__ v4 = reinterpret_cast<const float4*>(values) + ((s + he) >> 2);
            int4 c0 = ldm(ci4), c1 = c0;
            float4 w0 = ldm(v4), w1 = w0;
            if (nch > 1) { c1 = ldm(ci4 + 1); w1 = ldm(v4 + 1); }
#pragma unroll 2
            for (int k = 2; k < nch; ++k) {         // prefetch chunk k, gather chunk k-2
                const int4 c2 = ldm(ci4 + k);
                const float4 w2 = ldm(v4 + k);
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
        if (i + k < n) a0 += ldm(values + s + i + k) * gx(x, ldm(col_idx + s + i + k));
    for (i += 3; i < n; ++i) a0 += ldm(values + s + i) * gx(x, ldm(col_idx + s + i));
    a0 += a1;
    a2 += a3;
    return a0 + a2;
}

// One slice of a long row, whole warp: lane-strided 16 B loads (512 B coalesced per request),
// three chunks resident (12 gathers in flight), plus one predicated 16 B chunk for the
// <=124 element remainder so rows of 33..127 nnz stay vectorised. Result valid in lane 0.
__device__ __forceinline__ float row_long(const int* __restrict__ col_idx,
                                          const float* __restrict__ values,
                                          const float* __restrict__ x,
                                          int s, int n, int lane, bool vec_ok) {
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    int p = 0;
    if (vec_ok) {
        const int lead = (int)((4u - ((unsigned)s & 3u)) & 3u);
        const int he = (lead < n) ? lead : n;
        if (lane < he) a0 += ldm(values + s + lane) * gx(x, ldm(col_idx + s + lane));
        p = he;
        const int4* __restrict__ ci4 = reinterpret_cast<const int4*>(col_idx) + ((s + he) >> 2);
        const float4* __restrict__ v4 = reinterpret_cast<const float4*>(values) + ((s + he) >> 2);
        const int nch = (n - he) >> 7;               // 128 elements per chunk (32 lanes x int4)
        if (nch > 0) {
            int4 c0 = ldm(ci4 + lane), c1 = c0, c2 = c0;
            float4 w0 = ldm(v4 + lane), w1 = w0, w2 = w0;
            if (nch > 1) { c1 = ldm(ci4 + 32 + lane); w1 = ldm(v4 + 32 + lane); }
            if (nch > 2) { c2 = ldm(ci4 + 64 + lane); w2 = ldm(v4 + 64 + lane); }
#pragma unroll 2
            for (int k = 3; k < nch; ++k) {          // prefetch chunk k, gather chunk k-3
                const int4 c3 = ldm(ci4 + k * 32 + lane);
                const float4 w3 = ldm(v4 + k * 32 + lane);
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
            const int off = (p - he) >> 2;           // chunk offset inside this row
            if (lane < ngrp) {
                const int4 c = ldm(ci4 + off + lane);
                const float4 w = ldm(v4 + off + lane);
                gather4(c, w, x, a0, a1, a2, a3);
            }
            p += ngrp << 2;
        }
    }
    for (int e = p + lane; e < n; e += 32) a0 += ldm(values + s + e) * gx(x, ldm(col_idx + s + e));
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
    __shared__ int sh_row[kWarpsPerBlock][kListPerWarp];   // per-warp long-row lists
    __shared__ int sh_s[kWarpsPerBlock][kListPerWarp];
    __shared__ int sh_n[kWarpsPerBlock][kListPerWarp];
    __shared__ int sh_cnt[kWarpsPerBlock];
    __shared__ float sh_part[kWarpsPerBlock];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const bool vec_ok = ((((size_t)col_idx | (size_t)values) & 15u) == 0u);
    const long long wcount = ((long long)rows + 31) >> 5;                        // 32-row windows
    const long long bcount = (wcount + kWarpsPerBlock - 1) / kWarpsPerBlock;      // batches
    const long long bstep = (long long)gridDim.x;

    for (long long b = (long long)blockIdx.x; b < bcount; b += bstep) {
        const long long w = b * kWarpsPerBlock + wid;                             // one window per warp
        const int r = (int)((w << 5) + (long long)lane);
        const bool inwin = (w < wcount);
        // One row_ptr load per lane; row_ptr[r+1] arrives by shuffle (only lane 31 loads it).
        const int s = (inwin && r <= rows) ? ldm(row_ptr + r) : 0;
        int e = __shfl_down_sync(0xffffffffu, s, 1);
        if (lane == 31) e = (inwin && (r + 1) <= rows) ? ldm(row_ptr + r + 1) : 0;
        const bool ok = inwin && (r < rows);
        const int n = e - s;
        const bool lng = ok && (n > kLong);

        if (ok && !lng) __stcs(y + r, row_short(col_idx, values, x, s, n, vec_ok));   // empty -> 0

        const unsigned m = __ballot_sync(0xffffffffu, lng);
        if (lng) {                                        // slot from the ballot, no atomics
            const int slot = __popc(m & ((1u << lane) - 1u));
            sh_row[wid][slot] = r;
            sh_s[wid][slot] = s;
            sh_n[wid][slot] = n;
        }
        if (lane == 0) sh_cnt[wid] = __popc(m);
        __syncthreads();

        for (int wq = 0; wq < kWarpsPerBlock; ++wq) {     // block-uniform drain order
            const int nl = sh_cnt[wq];
            for (int k = 0; k < nl; ++k) {
                const int rr = sh_row[wq][k];
                const int ss = sh_s[wq][k];
                const int nn = sh_n[wq][k];
                if (nn <= kSplit) {                       // one warp owns the row
                    if (wid == ((wq + k) & (kWarpsPerBlock - 1))) {
                        const float acc = row_long(col_idx, values, x, ss, nn, lane, vec_ok);
                        if (lane == 0) __stcs(y + rr, acc);
                    }
                } else {                                  // every warp takes a slice
                    const int lo = (int)(((long long)nn * wid) / kWarpsPerBlock);
                    const int hi = (int)(((long long)nn * (wid + 1)) / kWarpsPerBlock);
                    const float acc = row_long(col_idx, values, x, ss + lo, hi - lo, lane, vec_ok);
                    if (lane == 0) sh_part[wid] = acc;
                    __syncthreads();
                    if (tid == 0) {
                        float t = 0.f;
#pragma unroll
                        for (int q = 0; q < kWarpsPerBlock; ++q) t += sh_part[q];
                        __stcs(y + rr, t);
                    }
                    __syncthreads();
                }
            }
        }
        __syncthreads();                                  // lists are reused next batch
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
