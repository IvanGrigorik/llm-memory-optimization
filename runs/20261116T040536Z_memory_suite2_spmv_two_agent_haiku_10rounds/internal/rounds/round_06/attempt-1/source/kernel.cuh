#include <cuda_runtime.h>
#include <stdint.h>

// CSR, 32 rows per warp group (round-4 base). Fast path now software-pipelined:
// row_ptr for group g+2*nw is loaded two iterations ahead, the first col/val window
// of group g+nw is prefetched one iteration ahead, so the col/val latency overlaps compute.
// Slow path (long row or misaligned) and qa/qb queueing are unchanged.
#define GROUP 32
#define CH 256
#define SPMV_QCAP (1 << 22)
#define MIN_BLOCKS 3
__device__ int g_cnt[2];
__device__ int g_qa[SPMV_QCAP];
__device__ int g_qb[SPMV_QCAP];

struct RP { int st, en, e0, e1; };
struct Win { int c[8]; float v[8]; };

__device__ __forceinline__ void load_rp(const int* __restrict__ row_ptr, int rows, int G, int g, int lane, RP& p) {
    const int gg = min(g, G - 1);
    const int base = gg * GROUP;
    const int r = base + lane;
    const bool valid = r < rows;
    p.st = valid ? row_ptr[r] : 0;
    p.en = valid ? row_ptr[r + 1] : 0;
    p.e0 = row_ptr[base];
    p.e1 = row_ptr[min(base + GROUP, rows)];
}

// Warp-uniform: fast path iff aligned and no row in the group is longer than GROUP.
__device__ __forceinline__ bool fast_ok(const RP& p, bool aligned) {
    const bool anylong = __any_sync(0xffffffffu, (p.en - p.st) > GROUP);
    return aligned && !anylong;
}

__device__ __forceinline__ void load_win(const int* __restrict__ col_idx, const float* __restrict__ values,
                                         int e0, int e1, int W, int lane, Win& w) {
    const int i0 = W + 8 * lane;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int idx = i0 + 4 * h;
        if (idx >= e0 && idx + 4 <= e1) {
            const int4 c4 = *reinterpret_cast<const int4*>(col_idx + idx);
            const float4 v4 = *reinterpret_cast<const float4*>(values + idx);
            w.c[4 * h + 0] = c4.x; w.c[4 * h + 1] = c4.y; w.c[4 * h + 2] = c4.z; w.c[4 * h + 3] = c4.w;
            w.v[4 * h + 0] = v4.x; w.v[4 * h + 1] = v4.y; w.v[4 * h + 2] = v4.z; w.v[4 * h + 3] = v4.w;
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int e = idx + j;
                const bool ok = e >= e0 && e < e1;
                w.c[4 * h + j] = ok ? col_idx[e] : 0;
                w.v[4 * h + j] = ok ? values[e] : 0.f;
            }
        }
    }
}

__global__ void __launch_bounds__(256, MIN_BLOCKS)
spmv_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const float* __restrict__ values,
            const float* __restrict__ x, float* __restrict__ y, int rows) {
    __shared__ float sp[8][CH];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nw = (gridDim.x * blockDim.x) >> 5;
    const bool aligned = ((((uintptr_t)col_idx) | ((uintptr_t)values)) & 15) == 0;
    const int G = (rows + GROUP - 1) / GROUP;

    // Pipeline state: rc = current group g, rn = group g+nw (window prefetched for it).
    RP rc, rn;
    load_rp(row_ptr, rows, G, gw, lane, rc);
    load_rp(row_ptr, rows, G, gw + nw, lane, rn);
    bool fc = fast_ok(rc, aligned);
    Win wc;
    if (fc) load_win(col_idx, values, rc.e0, rc.e1, rc.e0 & ~3, lane, wc);

    for (int g = gw; g < G; g += nw) {
        // Issue loads for future groups first so they overlap this group's work.
        RP rn2;
        load_rp(row_ptr, rows, G, g + 2 * nw, lane, rn2);
        const int gN = g + nw;
        bool fn = false;
        Win wn;
        if (gN < G) {
            fn = fast_ok(rn, aligned);
            if (fn) load_win(col_idx, values, rn.e0, rn.e1, rn.e0 & ~3, lane, wn);
        }

        const int base = g * GROUP;
        const int r = base + lane;
        const bool valid = r < rows;
        if (fc) {
            float acc = 0.f;
            const int es = rc.e0 & ~3;
            Win w = wc;
            for (int W = es; W < rc.e1; W += CH) {
                if (W != es) load_win(col_idx, values, rc.e0, rc.e1, W, lane, w);
                float xv[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int e = W + 8 * lane + j;
                    const bool ok = e >= rc.e0 && e < rc.e1;
                    xv[j] = ok ? x[w.c[j]] : 0.f;
                    sp[wid][8 * lane + j] = w.v[j] * xv[j];
                }
                __syncwarp();
                if (valid) {
                    const int lo = max(rc.st, W), hi = min(rc.en, W + CH);
                    for (int e = lo; e < hi; ++e) acc += sp[wid][e - W];
                }
                __syncwarp();
            }
            if (valid) y[r] = acc;
        } else {
            if (valid) {
                const int st = rc.st, en = rc.en;
                const bool longr = (en - st) > GROUP;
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

        // Shift pipeline.
        rc = rn;
        fc = fn;
        wc = wn;
        rn = rn2;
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
    (void)nnz;
    if (rows <= 0) return;
    static int* cnt = nullptr;
    static size_t win_max = 0;
    static bool l2_init = false;
    static int resident = 0;
    if (!l2_init) {
        l2_init = true;
        int dev = 0, wmax = 0, pmax = 0, sms = 0, nb = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&wmax, cudaDevAttrMaxAccessPolicyWindowSize, dev);
        cudaDeviceGetAttribute(&pmax, cudaDevAttrMaxPersistingL2CacheSize, dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        win_max = wmax > 0 ? (size_t)wmax : 0;
        if (pmax > 0) cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, (size_t)pmax);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, spmv_kernel, 256, 0);
        resident = (nb > 0 && sms > 0) ? nb * sms : 142 * MIN_BLOCKS;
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
    if (grid > resident) grid = resident;
    if (grid < 1) grid = 1;
    spmv_kernel<<<grid, 256, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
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
