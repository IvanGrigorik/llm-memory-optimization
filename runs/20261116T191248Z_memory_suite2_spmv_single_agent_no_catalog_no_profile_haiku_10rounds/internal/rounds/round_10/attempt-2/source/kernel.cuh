// CSR SpMV, nnz-balanced merge-style decomposition, no memset and almost no atomics.
// Pre-kernel: row boundary of every 16384-nonzero chunk, and zeroing of the single row straddling each
// boundary (the only rows that receive atomic partial sums). Main kernel: 1024 threads x 16 products staged
// in dynamic shared memory; rows fully inside a chunk (including empty rows) are plain-stored, straddling
// rows are atomically added. Long segments (>16) are reduced by whole warps.
#include <cuda_runtime.h>

#define SPMV_T 1024
#define SPMV_VT 16
#define SPMV_CH (SPMV_T * SPMV_VT)
#define SPMV_MAX_BLOCKS (1 << 19)  // nnz <= INT_MAX  =>  ceil(nnz / SPMV_CH) <= 2^17
#define SPMV_SHORT 16
#define SPMV_MAXLONG 1024           // long segments per chunk <= CH / (SHORT+1) = 964
#define SPMV_SMEM_BYTES ((SPMV_CH + 3 * SPMV_MAXLONG + 1) * 4)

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
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* prod = reinterpret_cast<float*>(smem_raw);
    int* lst_rf = reinterpret_cast<int*>(prod + SPMV_CH);
    int* lst_s = lst_rf + SPMV_MAXLONG;
    int* lst_e = lst_s + SPMV_MAXLONG;
    int* lst_n_p = lst_e + SPMV_MAXLONG;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int b = blockIdx.x;
    const int e0 = b * SPMV_CH;
    if (e0 >= nnz) return;
    const int e1 = min(nnz, e0 + SPMV_CH);
    const int n = e1 - e0;
    const int s0 = g_spmv_bnd[b];
    const int s1 = g_spmv_bnd[b + 1];
    if (tid == 0) *lst_n_p = 0;

#pragma unroll
    for (int i = 0; i < SPMV_VT; ++i) {
        const int k = tid + i * SPMV_T;
        if (k < n) {
            const int e = e0 + k;
            prod[k] = __ldcs(values + e) * __ldcg(x + __ldcs(col_idx + e));
        }
    }
    const int rs = s0 > 0 ? s0 - 1 : 0;  // row straddling e0 (may contribute partially)
    __syncthreads();
    for (int r = rs + tid; r < s1; r += SPMV_T) {
        const int a = row_ptr[r], bb = row_ptr[r + 1];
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
            const int j = atomicAdd(lst_n_p, 1);
            lst_rf[j] = r * 2 + (full ? 1 : 0);
            lst_s[j] = st;
            lst_e[j] = en;
        }
    }
    __syncthreads();
    // Long segments: one warp per segment, lanes stride over it, warp-reduce, one store/atomic per row.
    const int cnt = *lst_n_p;
    for (int j = warp; j < cnt; j += SPMV_T / 32) {
        const int st = lst_s[j], en = lst_e[j];
        float sum = 0.f;
        for (int k = st + lane; k < en; k += 32) sum += prod[k];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
        if (lane == 0) {
            const int rf = lst_rf[j];
            if (rf & 1) y[rf >> 1] = sum;
            else atomicAdd(y + (rf >> 1), sum);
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
    cudaFuncSetAttribute(spmv_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SPMV_SMEM_BYTES);
    spmv_kernel<<<nb, SPMV_T, SPMV_SMEM_BYTES, stream>>>(row_ptr, col_idx, values, x, y, rows, (int)nnz);
}
