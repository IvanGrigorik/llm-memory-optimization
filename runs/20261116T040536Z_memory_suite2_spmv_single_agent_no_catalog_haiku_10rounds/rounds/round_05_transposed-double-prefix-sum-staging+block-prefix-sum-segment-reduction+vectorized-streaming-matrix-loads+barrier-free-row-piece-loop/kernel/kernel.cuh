// CSR SpMV, nnz-balanced tiles of 2048 consecutive nonzeros (256 threads x 8 contiguous elements).
// Block-wide double prefix sum of products; each row piece is two lookups (no divergent loops).
// Prefix is stored transposed (index j*256+t) so stores are bank-conflict free.
// Rows fully inside a tile are stored directly; rows crossing tile edges use atomicAdd into a zeroed y.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

#define SPMV_THREADS 256
#define SPMV_EPT 8
#define SPMV_TILE (SPMV_THREADS * SPMV_EPT)
#define SPMV_PIDX(q) ((((q) & 7) << 8) | ((q) >> 3))

__global__ void __launch_bounds__(SPMV_THREADS)
spmv_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
            const float* __restrict__ values, const float* __restrict__ x, float* __restrict__ y,
            int rows, int nnz) {
    __shared__ double pin[SPMV_TILE];
    __shared__ double wsum[SPMV_THREADS / 32];
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int s = blockIdx.x * SPMV_TILE;
    const int e_end = min(s + SPMV_TILE, nnz);
    const int b8 = s + SPMV_EPT * t;

    // 1. Matrix loads: 8 contiguous elements per thread (vector loads when fully inside the tile).
    int c[SPMV_EPT];
    float v[SPMV_EPT];
    const bool aligned = ((((uintptr_t)col_idx) | ((uintptr_t)values)) & 15) == 0;
    if (aligned && b8 + SPMV_EPT <= e_end) {
        const int4 c0 = __ldcs(reinterpret_cast<const int4*>(col_idx + b8));
        const int4 c1 = __ldcs(reinterpret_cast<const int4*>(col_idx + b8) + 1);
        const float4 v0 = __ldcs(reinterpret_cast<const float4*>(values + b8));
        const float4 v1 = __ldcs(reinterpret_cast<const float4*>(values + b8) + 1);
        c[0] = c0.x; c[1] = c0.y; c[2] = c0.z; c[3] = c0.w;
        c[4] = c1.x; c[5] = c1.y; c[6] = c1.z; c[7] = c1.w;
        v[0] = v0.x; v[1] = v0.y; v[2] = v0.z; v[3] = v0.w;
        v[4] = v1.x; v[5] = v1.y; v[6] = v1.z; v[7] = v1.w;
    } else {
#pragma unroll
        for (int j = 0; j < SPMV_EPT; ++j) {
            const int e = b8 + j;
            if (e < e_end) {
                c[j] = __ldcs(col_idx + e);
                v[j] = __ldcs(values + e);
            } else {
                c[j] = 0;
                v[j] = 0.0f;
            }
        }
    }
    float pr[SPMV_EPT];
#pragma unroll
    for (int j = 0; j < SPMV_EPT; ++j) pr[j] = v[j] * __ldg(x + c[j]);

    // 2. ra = max r in [0, rows] with row_ptr[r] <= s. Each warp runs a 33-way search with ballots.
    int lo = 0, hi = rows + 1;
    while (hi - lo > 1) {
        const int len = hi - lo;
        const int p = lo + (int)(((long long)(lane + 1) * len) / 33);
        const bool valid = (p > lo) && (p < hi);
        int pv = 0;
        if (valid) pv = row_ptr[p];
        const bool tr = valid && (pv <= s);
        const bool fl = valid && (pv > s);
        const unsigned mt = __ballot_sync(0xffffffffu, tr);
        const unsigned mf = __ballot_sync(0xffffffffu, fl);
        if (mt) lo = __shfl_sync(0xffffffffu, p, 31 - __clz(mt));
        if (mf) hi = __shfl_sync(0xffffffffu, p, __ffs(mf) - 1);
    }
    const int ra = lo;

    // 3. Block inclusive prefix sum in double. Thread t owns positions 8t..8t+7.
    double run = 0.0;
    double lp[SPMV_EPT];
#pragma unroll
    for (int j = 0; j < SPMV_EPT; ++j) {
        run += (double)pr[j];
        lp[j] = run;
    }
    const double tot = run;
    double ws = tot;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const double o = __shfl_up_sync(0xffffffffu, ws, off);
        if (lane >= off) ws += o;
    }
    if (lane == 31) wsum[warp] = ws;
    __syncthreads();
    if (t == 0) {
        double acc = 0.0;
        for (int w = 0; w < SPMV_THREADS / 32; ++w) {
            const double tmp = wsum[w];
            wsum[w] = acc;
            acc += tmp;
        }
    }
    __syncthreads();
    const double excl = (ws - tot) + wsum[warp];
#pragma unroll
    for (int j = 0; j < SPMV_EPT; ++j) pin[j * SPMV_THREADS + t] = excl + lp[j];
    __syncthreads();

    // 4. One thread per row piece, no barriers. Chunks of 256 rows; next chunk checked uniformly.
    for (int base = ra; ; base += SPMV_THREADS) {
        const int r = base + t;
        const bool inr = r < rows;
        int rs = 0, re = 0;
        if (inr) {
            rs = row_ptr[r];
            re = row_ptr[r + 1];
        }
        const int nxt = row_ptr[min(base + SPMV_THREADS, rows)];  // row_ptr[rows] = nnz >= e_end
        if (inr && rs < e_end) {
            const int ps = max(rs, s);
            const int pe = min(re, e_end);
            if (pe > ps) {
                const int a = ps - s, b = pe - s;
                const double hi_v = pin[SPMV_PIDX(b - 1)];
                const double lo_v = (a > 0) ? pin[SPMV_PIDX(a - 1)] : 0.0;
                const float sum = (float)(hi_v - lo_v);
                if (rs >= s && re <= e_end) y[r] = sum;
                else atomicAdd(y + r, sum);
            }
        }
        if (nxt >= e_end) break;
    }
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    (void)cols;
    if (rows <= 0) return;
    // Boundary rows accumulate with atomicAdd, so y must start at zero. Empty rows keep this zero.
    cudaMemsetAsync(y, 0, sizeof(float) * (size_t)rows, stream);
    if (nnz <= 0) return;
    const int grid = (int)((nnz + SPMV_TILE - 1) / SPMV_TILE);
    spmv_kernel<<<grid, SPMV_THREADS, 0, stream>>>(row_ptr, col_idx, values, x, y, rows, (int)nnz);
}
