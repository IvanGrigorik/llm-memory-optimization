// CSR SpMV (float32): one warp owns a window of 32 consecutive rows and streams that
// window's contiguous element range, so every col_idx/values request is coalesced.
// Round 3 changes vs round 2:
//  * uncoalesced access: round 2 gave one lane per row, so each warp request touched 32
//    different 32 B sectors (8x the ideal). Now the 32 lanes walk the window's element
//    range lane-strided -> 128 B (scalar) / 512 B (int4) coalesced transactions.
//  * unvectorized loads: the 16 B aligned bulk of the window is read as int4/float4
//    (4 elements per lane); a <=3 element scalar head reaches alignment and a <128
//    element scalar lane-strided tail closes the window, so nothing is skipped or
//    re-read and no access leaves the window.
//  * per-row sums live in a per-warp 32-entry shared tile (atomicAdd); rows never
//    straddle a window and same-row runs inside one int4 merge into a single atomic.
//  * round 2's persisting L2 access-policy window on x is kept.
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
constexpr int kWin = 32;   // rows per warp window (must equal the warp size)

// Advance the per-lane row cursor to the row owning window-relative element e.
__device__ __forceinline__ void bump(int& cur, const int* __restrict__ srp, int nr, int e) {
    while (cur + 1 < nr && srp[cur + 1] <= e) ++cur;
}

__device__ __forceinline__ void spmv_window(const int* __restrict__ row_ptr,
                                            const int* __restrict__ col_idx,
                                            const float* __restrict__ values,
                                            const float* __restrict__ x,
                                            float* __restrict__ y,
                                            int r0, int rows, int lane, bool vec_ok,
                                            float* __restrict__ sacc, int* __restrict__ srp) {
    const int nr = (rows - r0 < kWin) ? (rows - r0) : kWin;
    const int S = row_ptr[r0];
    if (lane <= nr) srp[lane] = row_ptr[r0 + lane] - S;              // window-relative starts
    if (lane == 0 && nr == kWin) srp[kWin] = row_ptr[r0 + kWin] - S;  // end of the window
    sacc[lane] = 0.0f;
    __syncwarp();
    const int E = srp[nr];

    int cur = 0;   // per-lane monotone row cursor inside the window
    int p = 0;     // window-relative element offset
    if (vec_ok) {
        // scalar head: at most 3 elements, up to the first 16 B aligned index
        const int lead = (int)((4u - ((unsigned)S & 3u)) & 3u);
        const int he = (lead < E) ? lead : E;
        if (lane < he) {
            const int c = col_idx[S + lane];
            const float v = values[S + lane];
            bump(cur, srp, nr, lane);
            atomicAdd(&sacc[cur], v * x[c]);
        }
        p = he;

        // vector body: 32 lanes x 4 elements = 128 contiguous elements per step
        const int4* __restrict__ ci4 = reinterpret_cast<const int4*>(col_idx);
        const float4* __restrict__ v4 = reinterpret_cast<const float4*>(values);
        while (p + 128 <= E) {
            const int q = (S + p) >> 2;
            const int4 c = ci4[q + lane];
            const float4 v = v4[q + lane];
            const int e = p + (lane << 2);
            float acc = v.x * x[c.x];
            bump(cur, srp, nr, e);
            int r = cur;
            float t = v.y * x[c.y];
            bump(cur, srp, nr, e + 1);
            if (cur == r) acc += t;
            else { atomicAdd(&sacc[r], acc); r = cur; acc = t; }
            t = v.z * x[c.z];
            bump(cur, srp, nr, e + 2);
            if (cur == r) acc += t;
            else { atomicAdd(&sacc[r], acc); r = cur; acc = t; }
            t = v.w * x[c.w];
            bump(cur, srp, nr, e + 3);
            if (cur == r) acc += t;
            else { atomicAdd(&sacc[r], acc); r = cur; acc = t; }
            atomicAdd(&sacc[r], acc);
            p += 128;
        }
    }

    // scalar tail (<128 elements, or the whole window when unaligned)
    for (int e = p + lane; e < E; e += 32) {
        const int c = col_idx[S + e];
        const float v = values[S + e];
        bump(cur, srp, nr, e);
        atomicAdd(&sacc[cur], v * x[c]);
    }

    __syncwarp();
    if (lane < nr) y[r0 + lane] = sacc[lane];   // empty rows -> y[r] = 0
    __syncwarp();
}

}  // namespace spmv_detail

__global__ void __launch_bounds__(spmv_detail::kThreads, 5)
spmv_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
            const float* __restrict__ values, const float* __restrict__ x,
            float* __restrict__ y, int rows) {
    __shared__ float sacc[spmv_detail::kWarpsPerBlock][spmv_detail::kWin];
    __shared__ int srp[spmv_detail::kWarpsPerBlock][spmv_detail::kWin + 1];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const bool vec_ok = ((((size_t)col_idx | (size_t)values) & 15u) == 0u);
    const long long nwin = ((long long)rows + spmv_detail::kWin - 1) >> 5;
    long long w = (long long)blockIdx.x * spmv_detail::kWarpsPerBlock + wid;
    const long long wstep = (long long)gridDim.x * spmv_detail::kWarpsPerBlock;
    for (; w < nwin; w += wstep)
        spmv_detail::spmv_window(row_ptr, col_idx, values, x, y, (int)(w << 5), rows, lane, vec_ok,
                                 sacc[wid], srp[wid]);
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    (void)nnz;
    if (rows <= 0) return;
    const long long windows = ((long long)rows + spmv_detail::kWin - 1) >> 5;
    long long need = (windows + spmv_detail::kWarpsPerBlock - 1) / spmv_detail::kWarpsPerBlock;
    if (need < 1) need = 1;

    static int sm_count = 0;
    if (sm_count <= 0) {
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0);
        if (sm_count <= 0) sm_count = 142;
    }
    const long long cap = (long long)sm_count * 5;   // one resident wave, grid-stride balances
    if (need > cap) need = cap;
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
