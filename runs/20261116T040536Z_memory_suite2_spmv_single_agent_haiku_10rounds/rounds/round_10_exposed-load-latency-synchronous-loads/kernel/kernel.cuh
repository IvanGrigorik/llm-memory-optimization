// CSR SpMV: warp-per-group (32 rows per warp). Each step covers 256 nonzeros (8 chunks of 32)
// with loads issued together. Chunks past the group's last nonzero are skipped (warp-uniform).
// Row ids come from a search over the group's row offsets, segment sums from a warp scan.
// Heavy groups (> DEFER_NNZ) use a block of 8 warps with per-warp partial sums (no atomics).
// Main grid is sized to the resident capacity (142 SMs x 6 blocks) so it runs in a single wave.
#include <cuda_runtime.h>

#define GRP 32
#define WPB 8
#define UNR 8
#define STEP (32 * UNR)
#define DEFER_NNZ 8192
#define MAX_GROUPS (1 << 22)
#define MAIN_BLOCKS (142 * 6)

__device__ int g_defer_cnt;
__device__ int g_defer_list[MAX_GROUPS];

// Process one step of STEP nonzeros starting at k0 for this warp; sm accumulates per-row sums.
__device__ __forceinline__ void step_warp(const int* rp, const int* __restrict__ col_idx,
                                          const float* __restrict__ values, const float* __restrict__ x,
                                          float* sm, int s, int e, int k0, int lane) {
    const unsigned full = 0xffffffffu;
    int cc[UNR];
    float vv[UNR];
#pragma unroll
    for (int u = 0; u < UNR; ++u) {
        const int kk = min(k0 + 32 * u + lane, e - 1);
        cc[u] = col_idx[kk];
        vv[u] = values[kk];
    }
    float pp[UNR];
#pragma unroll
    for (int u = 0; u < UNR; ++u) {
        const int k = k0 + 32 * u + lane;
        pp[u] = (k < e) ? vv[u] * x[cc[u]] : 0.f;
    }
#pragma unroll
    for (int u = 0; u < UNR; ++u) {
        if (k0 + 32 * u < e) {  // warp-uniform: skip chunks past the end
            const int k = k0 + 32 * u + lane;
            const int kk = min(k, e - 1);
            // row-local index b and its start: largest i in [0,31] with rp[i] <= kk
            int b = 0, start = s;
#pragma unroll
            for (int st = 16; st >= 1; st >>= 1) {
                const int v = rp[b + st];
                const bool take = v <= kk;
                b = take ? b + st : b;
                start = take ? v : start;
            }
            // segmented inclusive scan: lane-d shares the row iff k-d >= start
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
}

__global__ void __launch_bounds__(256) spmv_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
                                                   const float* __restrict__ values, const float* __restrict__ x,
                                                   float* __restrict__ y, int rows) {
    __shared__ int s_rp[WPB][GRP + 1];
    __shared__ float s_sum[WPB][GRP];
    const int wib = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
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
        for (int k0 = s; k0 < e; k0 += STEP) step_warp(rp, col_idx, values, x, sm, s, e, k0, lane);
        __syncwarp();
        if (lane < nr) y[r0 + lane] = sm[lane];
        __syncwarp();
    }
}

// Heavy groups: block of 8 warps per group; warp w handles steps w, w+8, ... with private row sums.
__global__ void __launch_bounds__(256) spmv_defer_kernel(const int* __restrict__ row_ptr,
                                                         const int* __restrict__ col_idx,
                                                         const float* __restrict__ values,
                                                         const float* __restrict__ x, float* __restrict__ y,
                                                         int rows) {
    __shared__ int s_rp[GRP + 1];
    __shared__ float s_sum[WPB][GRP];
    const int t = threadIdx.x;
    const int w = t >> 5;
    const int lane = t & 31;
    const int cnt = g_defer_cnt;
    for (int i = blockIdx.x; i < cnt; i += gridDim.x) {
        const int g = g_defer_list[i];
        const int r0 = g * GRP;
        const int nr = min(GRP, rows - r0);
        if (t <= GRP) s_rp[t] = row_ptr[min(r0 + t, rows)];
        s_sum[w][lane] = 0.f;
        __syncthreads();
        const int s = s_rp[0];
        const int e = s_rp[GRP];
        for (int k0 = s + w * STEP; k0 < e; k0 += WPB * STEP)
            step_warp(s_rp, col_idx, values, x, s_sum[w], s, e, k0, lane);
        __syncthreads();
        if (t < nr) {
            float a = 0.f;
#pragma unroll
            for (int ww = 0; ww < WPB; ++ww) a += s_sum[ww][t];
            y[r0 + t] = a;
        }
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
    if (blocks1 > MAIN_BLOCKS) blocks1 = MAIN_BLOCKS;
    if (blocks1 < 1) blocks1 = 1;
    spmv_kernel<<<blocks1, 256, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
    spmv_defer_kernel<<<2048, 256, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
}
