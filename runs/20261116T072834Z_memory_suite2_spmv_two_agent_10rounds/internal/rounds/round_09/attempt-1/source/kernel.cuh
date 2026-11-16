// CSR SpMV (float32), round 9 = round 6 + the selected strategy (exposed load latency).
//  * exposed load latency: each lane now owns two rows (64 rows per warp). Both rows'
//    row_ptr boundaries are loaded together and their int4/float4 chunk loads are
//    interleaved inside one stage, so the row_ptr -> matrix -> x-gather chain of one row
//    overlaps the other row's chain instead of being exposed once per row.
//  * kept from round 6: 16 B int4/float4 matrix loads, block-cooperative slicing of rows
//    above kSplit, exactly one y store per row, persisting L2 window on x, 256 threads,
//    __launch_bounds__(256,4).
#pragma once
#include <cuda_runtime.h>

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 11080)
#define SPVM_LAUNCH_EX 1
#else
#define SPVM_LAUNCH_EX 0
#endif

namespace spmv_detail {

constexpr int kThreads = 256;
constexpr int kWarpsPerBlock = kThreads / 32;         // 8
constexpr int kLong = 32;                             // rows longer than this leave the lane path
constexpr int kSplit = 2048;                          // longer rows are cut across the block's warps
constexpr int kPerLane = 2;                           // independent row chains per lane
constexpr int kPerWarp = 32 * kPerLane;               // 64 rows per warp
constexpr int kListMax = kWarpsPerBlock * kPerWarp;   // 512

__device__ __forceinline__ int head_len(int s, int n) {
    const int lead = (int)((4u - ((unsigned)s & 3u)) & 3u);
    return (lead < n) ? lead : n;
}

// N short rows (each n <= kLong) owned by one lane: the <=3 element scalar heads, the
// 16 B chunk stages and the predicated tails of all N rows are interleaved, so the N
// dependent chains (row_ptr already resolved by the caller) progress together and the
// next stage's matrix loads are issued while the current stage's gathers are in flight.
template <int N>
__device__ __forceinline__ void rows_short(const int* __restrict__ col_idx,
                                           const float* __restrict__ values,
                                           const float* __restrict__ x,
                                           const int (&s)[N], const int (&n)[N], bool vec_ok,
                                           float (&out)[N]) {
    float a0[N], a1[N];
    int i[N], m[N];
#pragma unroll
    for (int j = 0; j < N; ++j) { a0[j] = 0.f; a1[j] = 0.f; i[j] = 0; m[j] = 0; }
    if (vec_ok) {
#pragma unroll
        for (int j = 0; j < N; ++j) i[j] = head_len(s[j], n[j]);
#pragma unroll
        for (int k = 0; k < 3; ++k)                  // <= 3 scalar elements per row, straight line
#pragma unroll
            for (int j = 0; j < N; ++j)
                if (k < i[j]) a0[j] += values[s[j] + k] * x[col_idx[s[j] + k]];
        int mmax = 0;
#pragma unroll
        for (int j = 0; j < N; ++j) { m[j] = (n[j] - i[j]) >> 2; if (m[j] > mmax) mmax = m[j]; }
        if (mmax > 0) {
            const int4* ci[N];
            const float4* vv[N];
#pragma unroll
            for (int j = 0; j < N; ++j) {
                ci[j] = reinterpret_cast<const int4*>(col_idx + s[j] + i[j]);
                vv[j] = reinterpret_cast<const float4*>(values + s[j] + i[j]);
            }
#pragma unroll 2
            for (int k = 0; k < mmax; ++k) {         // 16 B chunk of every row per stage
#pragma unroll
                for (int j = 0; j < N; ++j) {
                    if (k < m[j]) {
                        const int4 c = ci[j][k];
                        const float4 w = vv[j][k];
                        a0[j] += w.x * x[c.x];
                        a1[j] += w.y * x[c.y];
                        a0[j] += w.z * x[c.z];
                        a1[j] += w.w * x[c.w];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < N; ++j) i[j] += (m[j] << 2);
        }
    }
#pragma unroll
    for (int k = 0; k < 3; ++k)                      // unrolled predicated tails
#pragma unroll
        for (int j = 0; j < N; ++j)
            if (i[j] + k < n[j]) a0[j] += values[s[j] + i[j] + k] * x[col_idx[s[j] + i[j] + k]];
#pragma unroll
    for (int j = 0; j < N; ++j) {
        int e = i[j] + 3;
        for (; e < n[j]; ++e) a0[j] += values[s[j] + e] * x[col_idx[s[j] + e]];   // scalar fallback
        out[j] = a0[j] + a1[j];
    }
}

// One slice of a long row, whole warp: lane-strided 16 B loads (512 B coalesced per
// request), 2 chunks resident (8 gathers in flight), 5-shuffle reduction; valid in lane 0.
__device__ __forceinline__ float row_long(const int* __restrict__ col_idx,
                                          const float* __restrict__ values,
                                          const float* __restrict__ x,
                                          int s, int n, int lane, bool vec_ok) {
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    int p = 0;
    if (vec_ok) {
        const int he = head_len(s, n);
        if (lane < he) a0 += values[s + lane] * x[col_idx[s + lane]];
        p = he;
        const int nch = (n - p) >> 7;                // 128 elements per chunk (32 lanes x int4)
        if (nch > 0) {
            const int4* __restrict__ ci4 = reinterpret_cast<const int4*>(col_idx) + ((s + p) >> 2);
            const float4* __restrict__ v4 = reinterpret_cast<const float4*>(values) + ((s + p) >> 2);
            int4 c0 = ci4[lane], c1 = c0;
            float4 w0 = v4[lane], w1 = w0;
            if (nch > 1) { c1 = ci4[32 + lane]; w1 = v4[32 + lane]; }
#pragma unroll 2
            for (int k = 2; k < nch; ++k) {          // prefetch chunk k, gather chunk k-2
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
            p += nch << 7;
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
    __shared__ int sh_cnt;                       // privatized long-row counter
    __shared__ int sh_row[kListMax];
    __shared__ int sh_s[kListMax];
    __shared__ int sh_n[kListMax];
    __shared__ float sh_part[kWarpsPerBlock];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const bool vec_ok = ((((size_t)col_idx | (size_t)values) & 15u) == 0u);
    const long long wcount = ((long long)rows + (kPerWarp - 1)) / kPerWarp;             // 64-row windows
    const long long bcount = (wcount + kWarpsPerBlock - 1) / kWarpsPerBlock;            // batches

    for (long long b = (long long)blockIdx.x; b < bcount; b += (long long)gridDim.x) {
        __syncthreads();                         // shared list is free again
        if (tid == 0) sh_cnt = 0;
        __syncthreads();

        const long long w = b * kWarpsPerBlock + wid;
        if (w < wcount) {
            const long long base = w * kPerWarp;
            int r[kPerLane], s[kPerLane], n[kPerLane];
            bool is_short[kPerLane];
#pragma unroll
            for (int j = 0; j < kPerLane; ++j) {
                r[j] = (int)(base + (long long)(j * 32 + lane));
                s[j] = 0; n[j] = 0;
                if (r[j] < rows) {               // both slots' boundaries issue together
                    s[j] = row_ptr[r[j]];
                    n[j] = row_ptr[r[j] + 1] - s[j];
                }
                is_short[j] = (r[j] < rows) && (n[j] <= kLong);
            }
            bool any = false;
#pragma unroll
            for (int j = 0; j < kPerLane; ++j) any |= is_short[j];
            if (any) {
                int ss[kPerLane], nn[kPerLane];
                float out[kPerLane];
#pragma unroll
                for (int j = 0; j < kPerLane; ++j) { ss[j] = s[j]; nn[j] = is_short[j] ? n[j] : 0; }
                rows_short<kPerLane>(col_idx, values, x, ss, nn, vec_ok, out);
#pragma unroll
                for (int j = 0; j < kPerLane; ++j) if (is_short[j]) y[r[j]] = out[j];   // empty -> 0
            }
#pragma unroll
            for (int j = 0; j < kPerLane; ++j) {
                if ((r[j] < rows) && (n[j] > kLong)) {
                    const int slot = atomicAdd(&sh_cnt, 1);
                    sh_row[slot] = r[j];
                    sh_s[slot] = s[j];
                    sh_n[slot] = n[j];
                }
            }
        }
        __syncthreads();

        const int nl = sh_cnt;                   // block-uniform
        for (int g = 0; g < nl; ++g) {
            const int rr = sh_row[g];
            const int ss = sh_s[g];
            const int nn = sh_n[g];
            if (nn <= kSplit) {
                if (wid == (g & (kWarpsPerBlock - 1))) {          // one warp owns the row
                    const float acc = row_long(col_idx, values, x, ss, nn, lane, vec_ok);
                    if (lane == 0) y[rr] = acc;
                }
            } else {                                          // every warp takes a slice
                const int lo = (int)(((long long)nn * wid) / kWarpsPerBlock);
                const int hi = (int)(((long long)nn * (wid + 1)) / kWarpsPerBlock);
                const float acc = row_long(col_idx, values, x, ss + lo, hi - lo, lane, vec_ok);
                __syncthreads();
                if (lane == 0) sh_part[wid] = acc;
                __syncthreads();
                if (tid == 0) {
                    float t = 0.f;
#pragma unroll
                    for (int k = 0; k < kWarpsPerBlock; ++k) t += sh_part[k];
                    y[rr] = t;
                }
            }
        }
    }
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    (void)nnz;
    if (rows <= 0) return;
    const long long windows = ((long long)rows + spmv_detail::kPerWarp - 1) / spmv_detail::kPerWarp;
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
