// CSR SpMV (float32), round 10 = round 6 + the uncoalesced-access fix.
//  * uncoalesced access: the short-row path (n <= 32, most of the nnz) used to load each
//    lane's own row straight from global, so one warp request touched up to 32 scattered
//    sectors (2x the ideal sectors, 8x the wavefronts). Each warp now stages its 32-row
//    window through shared memory in passes of 256 elements with fully coalesced 128 B
//    requests, and every lane gathers its own row's slice out of shared (one padding word
//    per 32 elements keeps those strided reads bank-conflict free). A pass that lies
//    completely inside one long row is skipped by ballot, so long rows still go to the
//    warp-cooperative path without duplicated traffic.
//  * kept from round 6: shared long-row work list with block-cooperative slicing of rows
//    > 2048 and one store per row, 16 B int4/float4 loads for long rows, block 256,
//    __launch_bounds__(256,4), 32-row warp windows, persisting L2 window on x.
#pragma once
#include <cuda_runtime.h>

#if defined(CUDART_VERSION) && (CUDART_VERSION >= 11080)
#define SPVM_LAUNCH_EX 1
#else
#define SPVM_LAUNCH_EX 0
#endif

namespace spmv_detail {

constexpr int kThreads = 256;
constexpr int kWarpsPerBlock = kThreads / 32;    // 8
constexpr int kLong = 32;                        // rows longer than this leave the lane-per-row path
constexpr int kSplit = 2048;                     // long rows above this are cut across all warps
constexpr int kListMax = kWarpsPerBlock * 32;    // worst case: every row of the block is long
constexpr int kChunk = 256;                      // staged elements per warp per pass
constexpr int kStride = kChunk + (kChunk >> 5);  // one padding word per 32 elements

// Short rows of one 32-row window, staged through shared memory: the window's element
// stream is loaded in passes of kChunk with coalesced 128 B requests, then each lane
// gathers its own row's slice from shared. Result is this lane's row sum.
__device__ __forceinline__ float rows_short(const int* __restrict__ col_idx,
                                            const float* __restrict__ values,
                                            const float* __restrict__ x,
                                            int* __restrict__ sh_c, float* __restrict__ sh_v,
                                            int B, int T, int s, int e, bool lng, int lane) {
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int base = 0; base < T; base += kChunk) {
        const int c0 = B + base;
        const int rest = T - base;
        const int clen = (rest < kChunk) ? rest : kChunk;
        const int c1 = c0 + clen;
        // a pass lying entirely inside one long row is handled by row_long
        if (__any_sync(0xffffffffu, lng && (s <= c0) && (c1 <= e))) continue;
        for (int i = lane; i < clen; i += 32) {          // coalesced 128 B per request
            const int si = i + (i >> 5);
            sh_c[si] = col_idx[c0 + i];
            sh_v[si] = values[c0 + i];
        }
        __syncwarp();
        if (!lng) {                                      // long rows are drained elsewhere
            const int lo = (s > c0) ? s : c0;
            const int hi = (e < c1) ? e : c1;
            const int cnt = hi - lo;
            const int q = lo - c0;
            int j = 0;
#pragma unroll 2
            for (; j + 4 <= cnt; j += 4) {               // 4 independent gathers in flight
                const int qa = q + j, qb = qa + 1, qc = qa + 2, qd = qa + 3;
                const int ia = qa + (qa >> 5), ib = qb + (qb >> 5);
                const int ic = qc + (qc >> 5), id = qd + (qd >> 5);
                const int ca = sh_c[ia], cb = sh_c[ib], cc = sh_c[ic], cd = sh_c[id];
                a0 += sh_v[ia] * x[ca];
                a1 += sh_v[ib] * x[cb];
                a2 += sh_v[ic] * x[cc];
                a3 += sh_v[id] * x[cd];
            }
            for (; j < cnt; ++j) {
                const int qq = q + j;
                const int ii = qq + (qq >> 5);
                a0 += sh_v[ii] * x[sh_c[ii]];
            }
        }
        __syncwarp();
    }
    a0 += a1;
    a2 += a3;
    return a0 + a2;
}

// One slice of a long row, whole warp: lane-strided 16 B loads (512 B coalesced per
// request) with a 3-deep prefetch, 5-shuffle reduction; result valid in lane 0.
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
    __shared__ int sh_col[kWarpsPerBlock][kStride];   // per-warp staging buffers
    __shared__ float sh_val[kWarpsPerBlock][kStride];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const bool vec_ok = ((((size_t)col_idx | (size_t)values) & 15u) == 0u);
    const long long wcount = ((long long)rows + 31) >> 5;                        // 32-row windows
    const long long bcount = (wcount + kWarpsPerBlock - 1) / kWarpsPerBlock;      // batches

    for (long long b = (long long)blockIdx.x; b < bcount; b += (long long)gridDim.x) {
        __syncthreads();                         // shared list is free again
        if (tid == 0) sh_cnt = 0;
        __syncthreads();

        const long long w = b * kWarpsPerBlock + wid;
        int s = 0, n = 0, r = 0;
        bool have = false;
        if (w < wcount) {
            const long long base = w << 5;
            r = (int)(base + (long long)lane);
            const int rr = (r < rows) ? r : rows;         // clamp: row_ptr[rows] is valid
            s = row_ptr[rr];
            have = (r < rows);
            n = have ? (row_ptr[rr + 1] - s) : 0;
        }
        const bool lng = have && (n > kLong);
        const int wend = __shfl_sync(0xffffffffu, s + n, 31);   // window element range
        const int wbeg = __shfl_sync(0xffffffffu, s, 0);
        const int T = wend - wbeg;

        float acc = 0.f;
        if (T > 0)                                    // warp-uniform: all lanes enter
            acc = rows_short(col_idx, values, x, sh_col[wid], sh_val[wid],
                             wbeg, T, s, s + n, lng, lane);
        if (have) {
            if (!lng) {
                y[r] = acc;                           // empty row -> 0
            } else {
                const int slot = atomicAdd(&sh_cnt, 1);
                sh_row[slot] = r;
                sh_s[slot] = s;
                sh_n[slot] = n;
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
                    const float a = row_long(col_idx, values, x, ss, nn, lane, vec_ok);
                    if (lane == 0) y[rr] = a;
                }
            } else {                                          // every warp takes a slice
                const int lo = (int)(((long long)nn * wid) / kWarpsPerBlock);
                const int hi = (int)(((long long)nn * (wid + 1)) / kWarpsPerBlock);
                const float a = row_long(col_idx, values, x, ss + lo, hi - lo, lane, vec_ok);
                __syncthreads();
                if (lane == 0) sh_part[wid] = a;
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
