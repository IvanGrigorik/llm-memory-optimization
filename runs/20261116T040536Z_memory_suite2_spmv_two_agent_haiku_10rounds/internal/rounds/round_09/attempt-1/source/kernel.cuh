#include <cuda_runtime.h>
#include <stdint.h>

// CSR, 32 rows per warp group (round-4 base).
// Fast path: coalesced int4/float4 loads, now software-pipelined in registers: the next
//   256-nnz window's col/val chunks are issued before the current window's x gathers and smem sums.
// Slow path (long rows or misaligned): unchanged lane-per-row with qa/qb queues.
#define GROUP 32
#define CH 256
#define SPMV_QCAP (1 << 22)
__device__ int g_cnt[2];
__device__ int g_qa[SPMV_QCAP];
__device__ int g_qb[SPMV_QCAP];

// staged index k -> padded index; keeps 4-element groups contiguous and float4-aligned
#define PADK(k) ((k) + 4 * ((k) >> 5))

struct Q {
    int c[4];
    float v[4];
};

// Load 4 consecutive nnz at idx (entries outside [e0,e1) are masked later).
__device__ __forceinline__ Q load_q(const int* __restrict__ col_idx, const float* __restrict__ values,
                                    int idx, int e0, int e1, int nnz) {
    Q q;
    if (idx < e1) {
        if (idx + 4 <= nnz) {
            const int4 c4 = *reinterpret_cast<const int4*>(col_idx + idx);
            const float4 v4 = *reinterpret_cast<const float4*>(values + idx);
            q.c[0] = c4.x; q.c[1] = c4.y; q.c[2] = c4.z; q.c[3] = c4.w;
            q.v[0] = v4.x; q.v[1] = v4.y; q.v[2] = v4.z; q.v[3] = v4.w;
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int e = idx + j;
                const bool ok = (e >= e0) && (e < e1);
                q.c[j] = ok ? col_idx[e] : 0;
                q.v[j] = ok ? values[e] : 0.f;
            }
        }
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) { q.c[j] = 0; q.v[j] = 0.f; }
    }
    return q;
}

// Gather x for the 4 entries of q (masked to the row window) and form products.
__device__ __forceinline__ float4 gather_q(const Q& q, const float* __restrict__ x, int idx, int e0, int e1) {
    float p[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int e = idx + j;
        const bool ok = (e >= e0) && (e < e1);
        const float xv = ok ? x[q.c[j]] : 0.f;
        p[j] = ok ? q.v[j] * xv : 0.f;
    }
    return make_float4(p[0], p[1], p[2], p[3]);
}

__global__ void __launch_bounds__(256, 3)
spmv_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const float* __restrict__ values,
            const float* __restrict__ x, float* __restrict__ y, int rows, int nnz) {
    __shared__ __align__(16) float sp[8][288];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nw = (gridDim.x * blockDim.x) >> 5;
    const bool aligned = ((((uintptr_t)col_idx) | ((uintptr_t)values)) & 15) == 0;
    const int G = (rows + GROUP - 1) / GROUP;
    for (int g = gw; g < G; g += nw) {
        const int base = g * GROUP;
        const int r = base + lane;
        const bool valid = r < rows;
        const int st = valid ? row_ptr[r] : 0;
        const int en = valid ? row_ptr[r + 1] : 0;
        const int e0 = row_ptr[base];
        const int e1 = row_ptr[min(base + GROUP, rows)];
        const bool longr = valid && (en - st) > GROUP;
        const bool anylong = __any_sync(0xffffffffu, longr);
        if (!anylong && aligned) {
            const int es = e0 & ~3;
            float acc = 0.f;
            // current window's chunks (h=0: k=4*lane, h=1: k=128+4*lane)
            Q a0 = load_q(col_idx, values, es + 4 * lane, e0, e1, nnz);
            Q a1 = load_q(col_idx, values, es + 128 + 4 * lane, e0, e1, nnz);
            for (int W = es; W < e1; W += CH) {
                // prefetch next window before this window's dependent x gathers
                const Q n0 = load_q(col_idx, values, W + CH + 4 * lane, e0, e1, nnz);
                const Q n1 = load_q(col_idx, values, W + CH + 128 + 4 * lane, e0, e1, nnz);
                *reinterpret_cast<float4*>(&sp[wid][PADK(4 * lane)]) =
                    gather_q(a0, x, W + 4 * lane, e0, e1);
                *reinterpret_cast<float4*>(&sp[wid][PADK(128 + 4 * lane)]) =
                    gather_q(a1, x, W + 128 + 4 * lane, e0, e1);
                __syncwarp();
                if (valid) {
                    const int lo = max(st, W), hi = min(en, W + CH);
                    for (int e = lo; e < hi; ++e) {
                        const int kk = e - W;
                        acc += sp[wid][PADK(kk)];
                    }
                }
                __syncwarp();
                a0 = n0;
                a1 = n1;
            }
            if (valid) y[r] = acc;
        } else {
            if (valid) {
                if (longr) {
                    const int len = en - st;
                    const int q = len > 2048 ? 1 : 0;
                    const int pos = atomicAdd(&g_cnt[q], 1);
                    if (pos < SPMV_QCAP) {
                        if (q) g_qb[pos] = r; else g_qa[pos] = r;
                    } else {
                        float s = 0.f;
                        for (int e = st; e < en; ++e) s += values[e] * x[col_idx[e]];
                        y[r] = s;
                    }
                } else {
                    float s = 0.f;
#pragma unroll 4
                    for (int e = st; e < en; ++e) s += values[e] * x[col_idx[e]];
                    y[r] = s;
                }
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
    if (rows <= 0) return;
    static int* cnt = nullptr;
    static size_t win_max = 0;
    static bool l2_init = false;
    if (!l2_init) {
        l2_init = true;
        int dev = 0, wmax = 0, pmax = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&wmax, cudaDevAttrMaxAccessPolicyWindowSize, dev);
        cudaDeviceGetAttribute(&pmax, cudaDevAttrMaxPersistingL2CacheSize, dev);
        win_max = wmax > 0 ? (size_t)wmax : 0;
        if (pmax > 0) cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, (size_t)pmax);
    }
    if (cnt == nullptr) {
        void* p = nullptr;
        cudaGetSymbolAddress(&p, g_cnt);
        cnt = static_cast<int*>(p);
    }
    cudaMemsetAsync(cnt, 0, 2 * sizeof(int), stream);

    // Pin x in L2 for the random gathers; matrix streams are evict-first.
    size_t xbytes = (size_t)cols * sizeof(float);
    if (xbytes > win_max) xbytes = win_max;
    const bool win = xbytes > 0 && win_max > 0;
    if (win) {
        cudaStreamAttrValue attr = {};
        attr.accessPolicyWindow.base_ptr = const_cast<float*>(x);
        attr.accessPolicyWindow.num_bytes = xbytes;
        attr.accessPolicyWindow.hitRatio = 1.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    }

    const int groups = (rows + GROUP - 1) / GROUP;
    int grid = (groups + 7) / 8;
    if (grid > 142 * 3) grid = 142 * 3;
    const int nnz32 = (int)nnz;
    spmv_kernel<<<grid, 256, 0, stream>>>(row_ptr, col_idx, values, x, y, rows, nnz32);
    spmv_qa_kernel<<<142 * 6, 256, 0, stream>>>(row_ptr, col_idx, values, x, y);
    spmv_qb_kernel<<<142 * 4, 256, 0, stream>>>(row_ptr, col_idx, values, x, y);

    if (win) {
        cudaStreamAttrValue attr = {};
        attr.accessPolicyWindow.base_ptr = nullptr;
        attr.accessPolicyWindow.num_bytes = 0;
        attr.accessPolicyWindow.hitRatio = 0.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
        cudaStreamSetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &attr);
    }
}
