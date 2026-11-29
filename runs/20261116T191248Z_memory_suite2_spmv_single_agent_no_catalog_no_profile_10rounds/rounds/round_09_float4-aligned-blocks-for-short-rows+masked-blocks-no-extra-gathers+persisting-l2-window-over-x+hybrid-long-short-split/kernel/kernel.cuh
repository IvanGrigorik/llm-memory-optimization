// Hybrid CSR SpMV with float4-vectorised short rows.
//   classify: rows with len > 64 -> compact list
//   long kernel: warp per row, coalesced strided loads
//   spmv_kernel: one thread per row for the short rows, now reading values/col_idx as 16B
//     aligned blocks: the same sectors are touched but 4 elements are delivered per access, so
//     both the loop trip count (warp divergence) and the LSU wavefront count drop ~3x.
//     Elements outside the row are masked out, so exactly len gathers of x are issued and the
//     accumulation order is unchanged (bit-identical to the scalar version).
// A persisting L2 window over x is attached to both launches.
#pragma once
#include <cuda_runtime.h>

#define LONG_T 64
#define WARP 32

static int* g_long_buf = nullptr;
static size_t g_long_cap = 0;

inline void spmv_ensure_scratch(size_t need_ints) {
    if (need_ints <= g_long_cap) return;
    if (g_long_buf) { cudaFree(g_long_buf); g_long_buf = nullptr; g_long_cap = 0; }
    size_t cap = need_ints + (need_ints >> 1) + 1024;
    int* p = nullptr;
    if (cudaMalloc((void**)&p, cap * sizeof(int)) == cudaSuccess) { g_long_buf = p; g_long_cap = cap; }
}

__global__ void spmv_classify_kernel(const int* __restrict__ row_ptr, int rows,
                                     int* __restrict__ long_list, int* __restrict__ counter) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    if (row_ptr[r + 1] - row_ptr[r] > LONG_T) {
        int idx = atomicAdd(counter, 1);
        long_list[idx] = r;
    }
}

__global__ void spmv_long_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
                                 const float* __restrict__ values, const float* __restrict__ x,
                                 float* __restrict__ y, const int* __restrict__ long_list,
                                 const int* __restrict__ counter) {
    const int nlong = *counter;
    const int lane = threadIdx.x & (WARP - 1);
    const int wpb = blockDim.x >> 5;
    int warp = blockIdx.x * wpb + (threadIdx.x >> 5);
    const int nwarps = gridDim.x * wpb;
    for (int i = warp; i < nlong; i += nwarps) {
        const int r = long_list[i];
        const int s = row_ptr[r];
        const int e_end = row_ptr[r + 1];
        float sum = 0.0f;
        #pragma unroll 4
        for (int e = s + lane; e < e_end; e += WARP)
            sum = fmaf(__ldcs(values + e), __ldg(x + __ldcs(col_idx + e)), sum);
        #pragma unroll
        for (int off = WARP / 2; off; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
        if (lane == 0) __stcs(y + r, sum);
    }
}

__global__ void spmv_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx,
                            const float* __restrict__ values, const float* __restrict__ x, float* __restrict__ y,
                            int rows, int nnz) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const int s = row_ptr[r];
    const int e = row_ptr[r + 1];
    if (e - s > LONG_T) return;   // handled by the warp kernel
    float sum = 0.0f;
    const int b0 = s & ~3;                       // 16B aligned block containing the row start
    const int nb = (e - b0 + 3) >> 2;
    for (int t = 0; t < nb; ++t) {
        const int b = b0 + (t << 2);
        if (b + 4 <= nnz) {
            const float4 v = *reinterpret_cast<const float4*>(values + b);
            const int4 c = *reinterpret_cast<const int4*>(col_idx + b);
            const int lo = s - b, hi = e - b;
            if (0 >= lo && 0 < hi) sum = fmaf(v.x, __ldg(x + c.x), sum);
            if (1 >= lo && 1 < hi) sum = fmaf(v.y, __ldg(x + c.y), sum);
            if (2 >= lo && 2 < hi) sum = fmaf(v.z, __ldg(x + c.z), sum);
            if (3 >= lo && 3 < hi) sum = fmaf(v.w, __ldg(x + c.w), sum);
        } else {
            const int lo = max(s, b), hi = min(e, b + 4);
            for (int j = lo; j < hi; ++j) sum = fmaf(values[j], __ldg(x + col_idx[j]), sum);
        }
    }
    __stcs(y + r, sum);
}

inline void launch_spmv(const int* row_ptr, const int* col_idx, const float* values, const float* x, float* y,
                        int rows, int cols, long long nnz, cudaStream_t stream) {
    if (rows <= 0) return;

    static size_t s_maxwin = 0;
    if (s_maxwin == 0) {
        int dev = 0;
        cudaGetDevice(&dev);
        int persist = 0, win = 0;
        cudaDeviceGetAttribute(&persist, cudaDevAttrMaxPersistingL2CacheSize, dev);
        cudaDeviceGetAttribute(&win, cudaDevAttrMaxAccessPolicyWindowSize, dev);
        if (persist > 0) (void)cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, (size_t)persist);
        s_maxwin = (win > 0) ? (size_t)win : 1;
    }

    cudaLaunchAttribute attr;
    int nattr = 0;
    size_t xb = (size_t)cols * sizeof(float);
    if (xb > s_maxwin) xb = s_maxwin;
    if (xb > 0) {
        attr.id = cudaLaunchAttributeAccessPolicyWindow;
        attr.val.accessPolicyWindow.base_ptr = (void*)x;
        attr.val.accessPolicyWindow.num_bytes = xb;
        attr.val.accessPolicyWindow.hitRatio = 1.0f;
        attr.val.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.val.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        nattr = 1;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.blockDim = dim3(256, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = nattr ? &attr : nullptr;
    cfg.numAttrs = nattr;

    long long bound = nnz / (LONG_T + 1) + 2;
    if (bound > (long long)rows) bound = rows;
    if (bound < 2) bound = 2;
    spmv_ensure_scratch((size_t)bound + 1);
    int* long_list = g_long_buf + 1;
    int* counter = g_long_buf;
    cudaMemsetAsync(counter, 0, sizeof(int), stream);
    spmv_classify_kernel<<<(rows + 255) / 256, 256, 0, stream>>>(row_ptr, rows, long_list, counter);

    cfg.gridDim = dim3(1136, 1, 1);
    if (cudaLaunchKernelEx(&cfg, spmv_long_kernel, row_ptr, col_idx, values, x, y, long_list, counter) != cudaSuccess) {
        (void)cudaGetLastError();
        spmv_long_kernel<<<1136, 256, 0, stream>>>(row_ptr, col_idx, values, x, y, long_list, counter);
    }

    int nnz_i = (int)nnz;
    cfg.gridDim = dim3((rows + 255) / 256, 1, 1);
    if (cudaLaunchKernelEx(&cfg, spmv_kernel, row_ptr, col_idx, values, x, y, rows, nnz_i) != cudaSuccess) {
        (void)cudaGetLastError();
        spmv_kernel<<<(rows + 255) / 256, 256, 0, stream>>>(row_ptr, col_idx, values, x, y, rows, nnz_i);
    }
}
