#include <cuda_runtime.h>
#include <stdint.h>

// CSR, 32 rows per warp group (round-7 base).
// Fast path: coalesced int4/float4 loads, gather x, padded smem staging written as float4.
// Bank-conflict tweak: segment-sum reads of the staged products are issued 4 at a time (independent LDS,
//   same summation order) so the padded smem reads overlap instead of serializing per element.
// Slow path (long rows or misaligned): unchanged lane-per-row with qa/qb queues.
#define GROUP 32
#define CH 256
#define SPMV_QCAP (1 << 22)
__device__ int g_cnt[2];
__device__ int g_qa[SPMV_QCAP];
__device__ int g_qb[SPMV_QCAP];

// staged index k -> padded index; keeps 4-element groups contiguous and float4-aligned
#define PADK(k) ((k) + 4 * ((k) >> 5))

__global__ void __launch_bounds__(256, 4)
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
            for (int W = es; W < e1; W += CH) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int k = 128 * h + 4 * lane;  // coalesced: lanes cover 512 B per instruction
                    const int idx = W + k;
                    int cj[4];
                    float vj[4];
                    bool ok[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int e = idx + j;
                        ok[j] = (e >= e0) && (e < e1);
                        cj[j] = 0;
                        vj[j] = 0.f;
                    }
                    if (idx < e1) {
                        if (idx + 4 <= nnz) {
                            const int4 c4 = *reinterpret_cast<const int4*>(col_idx + idx);
                            const float4 v4 = *reinterpret_cast<const float4*>(values + idx);
                            cj[0] = c4.x; cj[1] = c4.y; cj[2] = c4.z; cj[3] = c4.w;
                            vj[0] = v4.x; vj[1] = v4.y; vj[2] = v4.z; vj[3] = v4.w;
                        } else {
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                if (ok[j]) { cj[j] = col_idx[idx + j]; vj[j] = values[idx + j]; }
                            }
                        }
                    }
                    float p[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float xv = ok[j] ? x[cj[j]] : 0.f;
                        p[j] = ok[j] ? vj[j] * xv : 0.f;
                    }
                    *reinterpret_cast<float4*>(&sp[wid][PADK(k)]) = make_float4(p[0], p[1], p[2], p[3]);
                }
                __syncwarp();
                if (valid) {
                    const int lo = max(st, W), hi = min(en, W + CH);
                    int e = lo;
                    // 4 independent padded smem reads per step; accumulation order unchanged
                    for (; e + 3 < hi; e += 4) {
                        const float a0 = sp[wid][PADK(e - W)];
                        const float a1 = sp[wid][PADK(e - W + 1)];
                        const float a2 = sp[wid][PADK(e - W + 2)];
                        const float a3 = sp[wid][PADK(e - W + 3)];
                        acc += a0;
                        acc += a1;
                        acc += a2;
                        acc += a3;
                    }
                    for (; e < hi; ++e) acc += sp[wid][PADK(e - W)];
                }
                __syncwarp();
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
    if (grid > 142 * 6) grid = 142 * 6;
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
