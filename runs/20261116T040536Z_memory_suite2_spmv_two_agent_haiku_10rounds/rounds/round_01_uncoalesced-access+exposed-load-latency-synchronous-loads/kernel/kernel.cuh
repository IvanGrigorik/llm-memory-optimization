#include <cuda_runtime.h>

// CSR split by row length.
// spmv_kernel: 8 lanes per row, 4 rows per warp group, 16 rows per warp iteration; rows of <=32 nnz are
//   computed directly with all loads issued up front. Longer rows are queued.
// spmv_qa_kernel: warp per queued row, 33..2048 nnz.
// spmv_qb_kernel: block per queued row, >2048 nnz.
#define SPMV_QCAP (1 << 22)
__device__ int g_cnt[2];
__device__ int g_qa[SPMV_QCAP];
__device__ int g_qb[SPMV_QCAP];

__global__ void __launch_bounds__(256)
spmv_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const float* __restrict__ values,
            const float* __restrict__ x, float* __restrict__ y, int rows) {
    const int lane = threadIdx.x & 31;
    const int sub = lane >> 3;
    const int k = lane & 7;
    const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nw = (gridDim.x * blockDim.x) >> 5;
    for (int base = gw * 16; base < rows; base += nw * 16) {
        int r[4], st[4], en[4];
        bool valid[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            r[g] = base + g * 4 + sub;
            valid[g] = r[g] < rows;
            st[g] = valid[g] ? row_ptr[r[g]] : 0;
            en[g] = valid[g] ? row_ptr[r[g] + 1] : 0;
        }
        bool direct[4], ovf[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int len = en[g] - st[g];
            direct[g] = valid[g] && len <= 32;
            ovf[g] = false;
            if (valid[g] && len > 32 && k == 0) {
                const int q = len > 2048 ? 1 : 0;
                const int pos = atomicAdd(&g_cnt[q], 1);
                if (pos < SPMV_QCAP) {
                    if (q) g_qb[pos] = r[g]; else g_qa[pos] = r[g];
                } else {
                    ovf[g] = true;
                }
            }
        }
        // all loads for the 4 groups x 4 passes issued before use
        float v[4][4], xv[4][4];
        int c[4][4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int e = st[g] + k + 8 * p;
                const bool ok = direct[g] && e < en[g];
                c[g][p] = ok ? col_idx[e] : 0;
                v[g][p] = ok ? values[e] : 0.f;
            }
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int e = st[g] + k + 8 * p;
                const bool ok = direct[g] && e < en[g];
                xv[g][p] = ok ? x[c[g][p]] : 0.f;
            }
        }
        float sum[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            sum[g] = 0.f;
#pragma unroll
            for (int p = 0; p < 4; ++p) sum[g] += v[g][p] * xv[g][p];
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            sum[g] += __shfl_xor_sync(0xffffffffu, sum[g], 4);
            sum[g] += __shfl_xor_sync(0xffffffffu, sum[g], 2);
            sum[g] += __shfl_xor_sync(0xffffffffu, sum[g], 1);
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            if (direct[g] && k == 0) y[r[g]] = sum[g];
            if (ovf[g]) {
                float s = 0.f;
                for (int e = st[g]; e < en[g]; ++e) s += values[e] * x[col_idx[e]];
                y[r[g]] = s;
            }
        }
    }
}

__global__ void __launch_bounds__(256)
spmv_qa_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const float* __restrict__ values,
               const float* __restrict__ x, float* __restrict__ y) {
    const int lane = threadIdx.x & 31;
    const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nw = (gridDim.x * blockDim.x) >> 5;
    const int n = min(g_cnt[0], SPMV_QCAP);
    for (int i = gw; i < n; i += nw) {
        const int r = g_qa[i];
        const int st = row_ptr[r], en = row_ptr[r + 1];
        float sum = 0.f;
        for (int b = st; b < en; b += 256) {
            float v[8], xv[8];
            int c[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int e = b + lane + 32 * u;
                const bool ok = e < en;
                c[u] = ok ? col_idx[e] : 0;
                v[u] = ok ? values[e] : 0.f;
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int e = b + lane + 32 * u;
                xv[u] = (e < en) ? x[c[u]] : 0.f;
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) sum += v[u] * xv[u];
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 16);
        sum += __shfl_xor_sync(0xffffffffu, sum, 8);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        if (lane == 0) y[r] = sum;
    }
}

__global__ void __launch_bounds__(256)
spmv_qb_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const float* __restrict__ values,
               const float* __restrict__ x, float* __restrict__ y) {
    __shared__ float red[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int n = min(g_cnt[1], SPMV_QCAP);
    for (int i = blockIdx.x; i < n; i += gridDim.x) {
        const int r = g_qb[i];
        const int st = row_ptr[r], en = row_ptr[r + 1];
        float sum = 0.f;
        for (int b = st; b < en; b += 2048) {
            float v[8], xv[8];
            int c[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int e = b + tid + 256 * u;
                const bool ok = e < en;
                c[u] = ok ? col_idx[e] : 0;
                v[u] = ok ? values[e] : 0.f;
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int e = b + tid + 256 * u;
                xv[u] = (e < en) ? x[c[u]] : 0.f;
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) sum += v[u] * xv[u];
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 16);
        sum += __shfl_xor_sync(0xffffffffu, sum, 8);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        if (lane == 0) red[wid] = sum;
        __syncthreads();
        if (wid == 0) {
            float s = lane < 8 ? red[lane] : 0.f;
            s += __shfl_xor_sync(0xffffffffu, s, 16);
            s += __shfl_xor_sync(0xffffffffu, s, 8);
            s += __shfl_xor_sync(0xffffffffu, s, 4);
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            if (lane == 0) y[r] = s;
        }
        __syncthreads();
    }
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    (void)cols;
    (void)nnz;
    if (rows <= 0) return;
    static int* cnt = nullptr;
    if (cnt == nullptr) {
        void* p = nullptr;
        cudaGetSymbolAddress(&p, g_cnt);
        cnt = static_cast<int*>(p);
    }
    cudaMemsetAsync(cnt, 0, 2 * sizeof(int), stream);
    const int warps_needed = (rows + 15) / 16;
    int grid = (warps_needed + 7) / 8;
    if (grid > 142 * 6) grid = 142 * 6;
    spmv_kernel<<<grid, 256, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
    spmv_qa_kernel<<<142 * 6, 256, 0, stream>>>(row_ptr, col_idx, values, x, y);
    spmv_qb_kernel<<<142 * 4, 256, 0, stream>>>(row_ptr, col_idx, values, x, y);
}
