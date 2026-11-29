// CSR SpMV, nnz-balanced merge-style decomposition.
// Each block owns a contiguous chunk of nnz (coalesced loads), stages products in shared memory,
// then sums the rows that start in its chunk (plus the row straddling its start) and atomically adds
// into y, which is zeroed by a memset on the same stream.
#include <cuda_runtime.h>

#define SPMV_T 256
#define SPMV_VT 16
#define SPMV_CH (SPMV_T * SPMV_VT)

// Returns first r in [0, rows] with rp[r] >= v (rp nondecreasing, rp[rows] >= v). Warp-cooperative 33-way search.
__device__ __forceinline__ int warp_lower_bound(const int* __restrict__ rp, int rows, int v, int lane) {
    const unsigned full = 0xffffffffu;
    int L = 0, H = rows;
    while (L < H) {
        const int m = L + ((H - L) * (lane + 1)) / 33;
        const bool p = __ldg(rp + m) < v;
        const int k = __popc(__ballot_sync(full, p));
        if (k > 0) L = __shfl_sync(full, m, k - 1) + 1;
        if (k < 32) H = __shfl_sync(full, m, k);
    }
    return L;
}

__global__ void __launch_bounds__(SPMV_T) spmv_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
                                                     const float* __restrict__ values, const float* __restrict__ x,
                                                     float* __restrict__ y, int rows, int nnz) {
    __shared__ float prod[SPMV_CH];
    __shared__ int srange[2];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int e0 = blockIdx.x * SPMV_CH;
    if (e0 >= nnz) return;
    const int e1 = min(nnz, e0 + SPMV_CH);
    const int n = e1 - e0;

    // Coalesced streaming loads of matrix entries; x gathers go through L2 normally.
#pragma unroll
    for (int i = 0; i < SPMV_VT; ++i) {
        const int k = tid + i * SPMV_T;
        if (k < n) {
            const int e = e0 + k;
            prod[k] = __ldcs(values + e) * __ldg(x + __ldcs(col_idx + e));
        }
    }
    // Warp 0 finds first row starting at/after e0; warp 1 finds first row starting at/after e1.
    if (warp < 2) {
        int a;
        if (warp == 1 && e1 == nnz) a = rows;
        else a = warp_lower_bound(row_ptr, rows, warp == 0 ? e0 : e1, lane);
        if (lane == 0) srange[warp] = a;
    }
    __syncthreads();
    const int s0 = srange[0], s1 = srange[1];
    const int rs = s0 > 0 ? s0 - 1 : 0;  // row straddling e0 (may contribute partially)
    for (int r = rs + tid; r < s1; r += SPMV_T) {
        const int a = row_ptr[r], b = row_ptr[r + 1];
        const int st = max(a, e0) - e0;
        const int en = min(b, e1) - e0;
        if (en > st) {
            float s = 0.f;
            for (int k = st; k < en; ++k) s += prod[k];
            atomicAdd(y + r, s);
        }
    }
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    (void)cols;
    if (rows > 0) cudaMemsetAsync(y, 0, sizeof(float) * (size_t)rows, stream);
    if (nnz <= 0) return;
    const int nb = (int)((nnz + SPMV_CH - 1) / SPMV_CH);
    spmv_kernel<<<nb, SPMV_T, 0, stream>>>(row_ptr, col_idx, values, x, y, rows, (int)nnz);
}
