// CSR SpMV (float32). One warp handles 4 consecutive rows, 8 lanes per row.
//  * rows are contiguous in the element arrays, so the four sub-groups together
//    cover ~32 consecutive elements: a warp request is a coalesced 128 B load
//    (fixes the scattered per-row loads of the seed).
//  * four independent load chains per warp plus a 2-way unrolled scalar tail
//    keep several gathers in flight instead of one dependent load at a time.
//  * long rows are streamed with int4/float4 (16 B per lane, 32 elements per
//    sub-group iteration) after a 0..3 element alignment prologue.
#pragma once
#include <cuda_runtime.h>

namespace spmv_detail {

// Sum of one row, cooperatively by 8 lanes (stride 8).
__device__ __forceinline__ float row_sum(const int* __restrict__ col_idx, const float* __restrict__ values,
                                         const float* __restrict__ x, int s, int e, int slane, bool vec_ok) {
    float sum = 0.0f;
    if (s >= e) return sum;
    int p = s;
    if (vec_ok) {
        const int a4 = (s + 3) & ~3;             // first 16 B aligned element of this row
        const int he = a4 < e ? a4 : e;
        if (slane < he - s) { const int i = s + slane; sum += values[i] * x[col_idx[i]]; }
        p = he;
        const int4* __restrict__ ci4 = reinterpret_cast<const int4*>(col_idx);
        const float4* __restrict__ v4 = reinterpret_cast<const float4*>(values);
        for (; p + 32 <= e; p += 32) {           // 8 lanes x 4 elements
            const int q = (p >> 2) + slane;
            const int4 c = ci4[q];
            const float4 v = v4[q];
            sum += v.x * x[c.x] + v.y * x[c.y] + v.z * x[c.z] + v.w * x[c.w];
        }
    }
    // scalar remainder (<= 31 elements after the vector body), 2 elements in flight
    int i = p + slane;
    for (; i + 8 < e; i += 16) {
        const int c0 = col_idx[i];
        const int c1 = col_idx[i + 8];
        const float v0 = values[i];
        const float v1 = values[i + 8];
        sum += v0 * x[c0] + v1 * x[c1];
    }
    if (i < e) sum += values[i] * x[col_idx[i]];
    return sum;
}

}  // namespace spmv_detail

__global__ void __launch_bounds__(256, 4)
spmv_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
            const float* __restrict__ values, const float* __restrict__ x, float* __restrict__ y, int rows) {
    const int lane = threadIdx.x & 31;
    const int sub = lane >> 3;       // which row of the group this lane serves
    const int slane = lane & 7;      // lane inside the 8-lane sub-group
    const int warps = blockDim.x >> 5;
    const bool vec_ok = ((((size_t)col_idx | (size_t)values) & 15u) == 0u);

    const long long ngroups = ((long long)rows + 3) >> 2;
    long long g = (long long)blockIdx.x * warps + (threadIdx.x >> 5);
    const long long gs = (long long)gridDim.x * warps;
    for (; g < ngroups; g += gs) {
        const int r = (int)(g << 2) + sub;
        float sum = 0.0f;
        if (r < rows) sum = spmv_detail::row_sum(col_idx, values, x, row_ptr[r], row_ptr[r + 1], slane, vec_ok);
        sum += __shfl_down_sync(0xffffffffu, sum, 4, 8);
        sum += __shfl_down_sync(0xffffffffu, sum, 2, 8);
        sum += __shfl_down_sync(0xffffffffu, sum, 1, 8);
        if (slane == 0 && r < rows) y[r] = sum;   // empty rows still get y[r] = 0
    }
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    (void)cols;
    (void)nnz;
    if (rows <= 0) return;
    const int threads = 256;
    const int warps_per_block = threads / 32;
    const long long groups = ((long long)rows + 3) >> 2;
    const long long need = (groups + warps_per_block - 1) / warps_per_block;
    static int sm_count = 0;
    if (sm_count <= 0) {
        cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, 0);
        if (sm_count <= 0) sm_count = 142;
    }
    const long long cap = (long long)sm_count * 4;   // one resident wave, grid-stride balances
    const int grid = (int)(need < cap ? need : cap);
    spmv_kernel<<<grid, threads, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
}
