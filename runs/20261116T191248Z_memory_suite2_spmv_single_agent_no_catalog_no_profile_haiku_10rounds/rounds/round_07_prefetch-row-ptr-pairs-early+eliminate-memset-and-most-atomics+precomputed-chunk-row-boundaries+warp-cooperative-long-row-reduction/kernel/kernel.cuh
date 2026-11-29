// CSR SpMV, nnz-balanced merge-style decomposition, no memset and almost no atomics.
// Pre-kernel: row boundary of every 4096-nonzero chunk, and zeroing of the single row straddling each
// boundary (the only rows that receive atomic partial sums). Main kernel: products staged in shared memory;
// rows fully inside a chunk (including empty rows) are plain-stored, straddling rows are atomically added.
// row_ptr pairs for the row loop are prefetched at kernel start (and one iteration ahead).
#include <cuda_runtime.h>

#define SPMV_T 256
#define SPMV_VT 16
#define SPMV_CH (SPMV_T * SPMV_VT)
#define SPMV_MAX_BLOCKS (1 << 19)  // nnz <= INT_MAX  =>  ceil(nnz / SPMV_CH) <= 2^19
#define SPMV_SHORT 16
#define SPMV_MAXLONG 256            // long segments per chunk <= CH / (SHORT+1) = 240

__device__ int g_spmv_bnd[SPMV_MAX_BLOCKS + 8];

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

// Warp w: boundary w = lb(w*CH) (first row with rp >= w*CH); also zero the row straddling the boundary
// (row lb-1), which is the only row that later receives atomic adds. Boundary nb = rows.
__global__ void spmv_bounds_kernel(const int* __restrict__ row_ptr, float* __restrict__ y, int rows, int nb) {
    const int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (w > nb) return;
    if (w == nb) {
        if (lane == 0) g_spmv_bnd[nb] = rows;
        return;
    }
    const int a = warp_lower_bound(row_ptr, rows, w * SPMV_CH, lane);
    if (lane == 0) {
        g_spmv_bnd[w] = a;
        if (a >= 1) y[a - 1] = 0.f;
    }
}

__global__ void __launch_bounds__(SPMV_T) spmv_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
                                                     const float* __restrict__ values, const float* __restrict__ x,
                                                     float* __restrict__ y, int rows, int nnz) {
    __shared__ float prod[SPMV_CH];
    __shared__ int lst_r[SPMV_MAXLONG], lst_s[SPMV_MAXLONG], lst_e[SPMV_MAXLONG], lst_f[SPMV_MAXLONG];
    __shared__ int lst_n;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int b = blockIdx.x;
    const int e0 = b * SPMV_CH;
    if (e0 >= nnz) return;
    const int e1 = min(nnz, e0 + SPMV_CH);
    const int n = e1 - e0;
    const int s0 = g_spmv_bnd[b];
    const int s1 = g_spmv_bnd[b + 1];
    const int rs = s0 > 0 ? s0 - 1 : 0;  // row straddling e0 (may contribute partially)
    if (tid == 0) lst_n = 0;

    // Prefetch first row_ptr pair of this thread's row loop before the product loads.
    int r = rs + tid;
    int pa = 0, pb = 0;
    if (r < s1) {
        pa = row_ptr[r];
        pb = row_ptr[r + 1];
    }

#pragma unroll
    for (int i = 0; i < SPMV_VT; ++i) {
        const int k = tid + i * SPMV_T;
        if (k < n) {
            const int e = e0 + k;
            prod[k] = __ldcs(values + e) * __ldcg(x + __ldcs(col_idx + e));
        }
    }
    __syncthreads();
    for (; r < s1; r += SPMV_T) {
        const int a = pa, bb = pb;
        const int rn = r + SPMV_T;
        if (rn < s1) {
            pa = row_ptr[rn];
            pb = row_ptr[rn + 1];
        }
        const bool full = (a >= e0) && (bb <= e1);
        const int st = max(a, e0) - e0;
        const int en = min(bb, e1) - e0;
        const int len = en - st;
        if (!full && len <= 0) continue;
        if (len <= SPMV_SHORT) {
            float sum = 0.f;
#pragma unroll 4
            for (int k = st; k < en; ++k) sum += prod[k];
            if (full) y[r] = sum;
            else atomicAdd(y + r, sum);
        } else {
            const int j = atomicAdd(&lst_n, 1);
            lst_r[j] = r;
            lst_s[j] = st;
            lst_e[j] = en;
            lst_f[j] = full;
        }
    }
    __syncthreads();
    // Long segments: one warp per segment, lanes stride over it, warp-reduce, one store/atomic per row.
    const int cnt = lst_n;
    for (int j = warp; j < cnt; j += SPMV_T / 32) {
        const int st = lst_s[j], en = lst_e[j];
        float sum = 0.f;
        for (int k = st + lane; k < en; k += 32) sum += prod[k];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
        if (lane == 0) {
            if (lst_f[j]) y[lst_r[j]] = sum;
            else atomicAdd(y + lst_r[j], sum);
        }
    }
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    (void)cols;
    if (nnz <= 0) {
        if (rows > 0) cudaMemsetAsync(y, 0, sizeof(float) * (size_t)rows, stream);
        return;
    }
    const int nb = (int)((nnz + SPMV_CH - 1) / SPMV_CH);
    const int warps = nb + 1;
    spmv_bounds_kernel<<<(warps * 32 + 255) / 256, 256, 0, stream>>>(row_ptr, y, rows, nb);
    spmv_kernel<<<nb, SPMV_T, 0, stream>>>(row_ptr, col_idx, values, x, y, rows, (int)nnz);
}
