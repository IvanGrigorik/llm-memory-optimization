// CSR SpMV: warp-per-group (32 rows per warp), segmented scan over 32-element chunks.
// Segment membership uses element indices and the row start (tracked in the search),
// so the scan needs one shuffle per step instead of two. Heavy groups (> DEFER_NNZ) go to a block kernel.
#include <cuda_runtime.h>

#define GRP 32
#define WPB 8
#define DEFER_NNZ 8192
#define MAX_GROUPS (1 << 22)

__device__ int g_defer_cnt;
__device__ int g_defer_list[MAX_GROUPS];

__global__ void __launch_bounds__(256) spmv_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
                                                   const float* __restrict__ values, const float* __restrict__ x,
                                                   float* __restrict__ y, int rows) {
    __shared__ int s_rp[WPB][GRP + 1];
    __shared__ float s_sum[WPB][GRP];
    const int wib = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const unsigned full = 0xffffffffu;
    int* rp = s_rp[wib];
    float* sm = s_sum[wib];
    const int ngroups = (rows + GRP - 1) / GRP;
    const int gstride = gridDim.x * WPB;
    for (int g = blockIdx.x * WPB + wib; g < ngroups; g += gstride) {
        const int r0 = g * GRP;
        const int nr = min(GRP, rows - r0);
        rp[lane] = row_ptr[min(r0 + lane, rows)];
        if (lane == 0) rp[GRP] = row_ptr[min(r0 + GRP, rows)];
        __syncwarp();
        const int s = rp[0];
        const int e = rp[GRP];
        if (e - s > DEFER_NNZ) {
            if (lane == 0) {
                int idx = atomicAdd(&g_defer_cnt, 1);
                g_defer_list[idx] = g;
            }
            __syncwarp();
            continue;
        }
        sm[lane] = 0.f;
        __syncwarp();
        for (int k0 = s; k0 < e; k0 += 128) {
            int cc[4];
            float vv[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int kk = min(k0 + 32 * u + lane, e - 1);
                cc[u] = col_idx[kk];
                vv[u] = values[kk];
            }
            float pp[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int k = k0 + 32 * u + lane;
                pp[u] = (k < e) ? vv[u] * x[cc[u]] : 0.f;
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int k = k0 + 32 * u + lane;
                const int kk = min(k, e - 1);
                // row-local index b and its start offset: largest i in [0,31] with rp[i] <= kk
                int b = 0, start = s;
#pragma unroll
                for (int st = 16; st >= 1; st >>= 1) {
                    const int v = rp[b + st];
                    const bool take = v <= kk;
                    b = take ? b + st : b;
                    start = take ? v : start;
                }
                // segmented inclusive scan: lane-d is in the same row iff k-d >= start
                float acc = pp[u];
#pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    const float t = __shfl_up_sync(full, acc, d);
                    if (lane >= d && k - d >= start) acc += t;
                }
                const int nk = __shfl_down_sync(full, b, 1);
                if (lane == 31 || nk != b) sm[b] += acc;
                __syncwarp();
            }
        }
        __syncwarp();
        if (lane < nr) y[r0 + lane] = sm[lane];
        __syncwarp();
    }
}

// Deferred heavy groups: one block (256 threads) per group, smem atomics.
__global__ void __launch_bounds__(256) spmv_defer_kernel(const int* __restrict__ row_ptr,
                                                         const int* __restrict__ col_idx,
                                                         const float* __restrict__ values,
                                                         const float* __restrict__ x, float* __restrict__ y,
                                                         int rows) {
    __shared__ int s_rp[GRP + 1];
    __shared__ float s_sum[GRP];
    const int t = threadIdx.x;
    const int cnt = g_defer_cnt;
    for (int i = blockIdx.x; i < cnt; i += gridDim.x) {
        const int g = g_defer_list[i];
        const int r0 = g * GRP;
        const int nr = min(GRP, rows - r0);
        if (t <= GRP) s_rp[t] = row_ptr[min(r0 + t, rows)];
        if (t < GRP) s_sum[t] = 0.f;
        __syncthreads();
        const int s = s_rp[0];
        const int e = s_rp[GRP];
        for (int k0 = s; k0 < e; k0 += 1024) {
            int cc[4];
            float vv[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int kk = min(k0 + 256 * u + t, e - 1);
                cc[u] = col_idx[kk];
                vv[u] = values[kk];
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int k = k0 + 256 * u + t;
                if (k < e) {
                    int b = 0;
#pragma unroll
                    for (int st = 16; st >= 1; st >>= 1)
                        if (s_rp[b + st] <= k) b += st;
                    atomicAdd(&s_sum[b], vv[u] * x[cc[u]]);
                }
            }
        }
        __syncthreads();
        if (t < nr) y[r0 + t] = s_sum[t];
        __syncthreads();
    }
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    (void)cols;
    (void)nnz;
    static int* cnt_ptr = nullptr;
    if (!cnt_ptr) {
        void* p = nullptr;
        cudaGetSymbolAddress(&p, g_defer_cnt);
        cnt_ptr = (int*)p;
    }
    cudaMemsetAsync(cnt_ptr, 0, sizeof(int), stream);
    const int ngroups = (rows + GRP - 1) / GRP;
    int blocks1 = (ngroups + WPB - 1) / WPB;
    if (blocks1 > 142 * 8) blocks1 = 142 * 8;
    if (blocks1 < 1) blocks1 = 1;
    spmv_kernel<<<blocks1, 256, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
    spmv_defer_kernel<<<2048, 256, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
}
