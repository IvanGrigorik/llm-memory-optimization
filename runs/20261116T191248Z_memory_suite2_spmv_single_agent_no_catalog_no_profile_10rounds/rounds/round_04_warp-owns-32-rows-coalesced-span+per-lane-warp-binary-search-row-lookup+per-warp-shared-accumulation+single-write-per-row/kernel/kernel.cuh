// Warp-group CSR SpMV:
//   - one warp owns 32 consecutive rows; its nnz span [row_ptr[r0], row_ptr[r1]) is contiguous,
//     so values/col_idx are read coalesced with lane stride 32 (no divergence, no sector spread).
//   - each lane finds the row of its own element with a 5-step warp binary search over the 32
//     row_ptr values held one per lane (__shfl_sync with a per-lane source lane).
//   - partial sums go to a per-warp 32-float shared slot; each row is owned by exactly one warp,
//     so y is written once per row (no global atomics, no memset, no classify pass).
#pragma once
#include <cuda_runtime.h>
#include <limits.h>

#define WARP 32
#define WPB 8          // warps per block => blockDim.x = 256

__global__ void spmv_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
                            const float* __restrict__ values, const float* __restrict__ x, float* __restrict__ y,
                            int rows, int ngroups) {
    __shared__ float sy[WPB * WARP];
    const int lane = threadIdx.x & (WARP - 1);
    const int wid = threadIdx.x >> 5;
    float* slot = sy + wid * WARP;

    const int stride = gridDim.x * WPB;
    for (int g = blockIdx.x * WPB + wid; g < ngroups; g += stride) {
        const int r0 = g * WARP;
        const int r1 = min(r0 + WARP, rows);
        const int rp = (r0 + lane < rows) ? row_ptr[r0 + lane] : INT_MAX;
        const int E0 = row_ptr[r0];
        const int E1 = row_ptr[r1];
        slot[lane] = 0.0f;
        __syncwarp();
        const int iters = (E1 - E0 + WARP - 1) >> 5;
        const int elast = E1 - 1;
        for (int i = 0; i < iters; ++i) {
            const int e = E0 + (i << 5) + lane;
            const int ec = e < E1 ? e : elast;
            const float v = values[ec];
            const int c = col_idx[ec];
            const float xv = __ldg(x + c);
            // largest k in [0,31] with rp_k <= ec   (rp_0 <= ec always holds)
            int lo = 0, hi = WARP - 1;
            #pragma unroll
            for (int s = 0; s < 5; ++s) {
                const int mid = (lo + hi + 1) >> 1;
                const int v2 = __shfl_sync(0xffffffffu, rp, mid);
                if (v2 <= ec) lo = mid; else hi = mid - 1;
            }
            if (e < E1) atomicAdd(slot + lo, v * xv);
        }
        __syncwarp();
        if (r0 + lane < rows) y[r0 + lane] = slot[lane];
        __syncwarp();
    }
}

inline int spmv_sm_count() {
    static int sms = 0;
    if (!sms) {
        int dev = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (sms <= 0) sms = 132;
    }
    return sms;
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    (void)cols;
    (void)nnz;
    if (rows <= 0) return;
    const int ngroups = (rows + WARP - 1) / WARP;
    long long need = ((long long)ngroups + WPB - 1) / WPB;
    long long maxb = (long long)spmv_sm_count() * 8;
    int blocks = (int)(need < maxb ? need : maxb);
    if (blocks < 1) blocks = 1;
    spmv_kernel<<<blocks, WPB * WARP, 0, stream>>>(row_ptr, col_idx, values, x, y, rows, ngroups);
}
