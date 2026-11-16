#include <cuda_runtime.h>
#include <stdint.h>

// CSR, 32 rows per warp group (round-4 base).
// Fast path: all col/val vector loads for a window are issued before any x gather, so the
//   DRAM latency of the two chunks overlaps. Tail chunks use a rare scalar fixup branch.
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
    const bool fastok = aligned && nnz >= 8;
    // last 4-aligned start whose 4 elements are fully inside the arrays
    const int lim = (nnz - 4) & ~3;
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
        if (!anylong && fastok) {
            const int es = e0 & ~3;
            float acc = 0.f;
            for (int W = es; W < e1; W += CH) {
                int4 c4[2];
                float4 v4[2];
                bool tl[2];
                // issue all vector loads of this window first (clamped, always in bounds)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int idx = W + 128 * h + 4 * lane;
                    const int ci = min(idx, lim);
                    c4[h] = __ldg(reinterpret_cast<const int4*>(col_idx + ci));
                    v4[h] = __ldg(reinterpret_cast<const float4*>(values + ci));
                    tl[h] = (idx > lim) && (idx < e1);
                }
                int cc[2][4];
                float vv[2][4];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    cc[h][0] = c4[h].x; cc[h][1] = c4[h].y; cc[h][2] = c4[h].z; cc[h][3] = c4[h].w;
                    vv[h][0] = v4[h].x; vv[h][1] = v4[h].y; vv[h][2] = v4[h].z; vv[h][3] = v4[h].w;
                }
                // rare tail chunk (array end): scalar fixup, warp-uniform branch
                if (__any_sync(0xffffffffu, tl[0] || tl[1])) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        if (tl[h]) {
                            const int idx = W + 128 * h + 4 * lane;
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int e = idx + j;
                                const bool ok = (e >= e0) && (e < e1);
                                cc[h][j] = ok ? col_idx[e] : 0;
                                vv[h][j] = ok ? values[e] : 0.f;
                            }
                        }
                    }
                }
                // all 8 x gathers per lane issued together
                float p[2][4];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int e = W + 128 * h + 4 * lane + j;
                        const bool ok = (e >= e0) && (e < e1);
                        const float xv = x[cc[h][j]];
                        p[h][j] = ok ? vv[h][j] * xv : 0.f;
                    }
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int k = 128 * h + 4 * lane;
                    *reinterpret_cast<float4*>(&sp[wid][PADK(k)]) = make_float4(p[h][0], p[h][1], p[h][2], p[h][3]);
                }
                __syncwarp();
                if (valid) {
                    const int lo = max(st, W), hi = min(en, W + CH);
                    for (int e = lo; e < hi; ++e) {
                        const int kk = e - W;
                        acc += sp[wid][PADK(kk)];
                    }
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
