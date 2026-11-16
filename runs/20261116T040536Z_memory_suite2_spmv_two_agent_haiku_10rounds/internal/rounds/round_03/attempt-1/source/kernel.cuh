#include <cuda_runtime.h>
#include <stdint.h>

// CSR, 32 rows per warp group.
// Fast path (all rows <=32 nnz, 16B-aligned arrays): group nnz range is contiguous; each lane loads 8
//   consecutive nnz with int4/float4, gathers x, stages products in padded shared memory, sums row segments.
// Slow path (group has a long row, or misaligned): lane-per-row; long rows are queued to spmv_qa/qb.
// Changes: padded smem index (k + k>>5) makes staging writes bank-conflict-free; next group's row_ptr is
//   prefetched one group ahead to hide load latency; grid sized to resident blocks (no second wave).
#define GROUP 32
#define CH 256
#define CHP (CH + CH / 32)
#define SPMV_QCAP (1 << 22)
__device__ int g_cnt[2];
__device__ int g_qa[SPMV_QCAP];
__device__ int g_qb[SPMV_QCAP];

__device__ __forceinline__ void load_group(const int* __restrict__ row_ptr, int rows, int g, int lane,
                                           int& r, bool& valid, int& st, int& en, int& e0, int& e1) {
    const int base = g * GROUP;
    r = base + lane;
    valid = r < rows;
    st = valid ? row_ptr[r] : 0;
    en = valid ? row_ptr[r + 1] : 0;
    e0 = row_ptr[base];
    e1 = row_ptr[min(base + GROUP, rows)];
}

__global__ void __launch_bounds__(256, 4)
spmv_kernel(const int* __restrict__ row_ptr, const int* __restrict__ col_idx, const float* __restrict__ values,
            const float* __restrict__ x, float* __restrict__ y, int rows) {
    __shared__ float sp[8][CHP];
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nw = (gridDim.x * blockDim.x) >> 5;
    const bool aligned = ((((uintptr_t)col_idx) | ((uintptr_t)values)) & 15) == 0;
    const int G = (rows + GROUP - 1) / GROUP;

    int r = 0, st = 0, en = 0, e0 = 0, e1 = 0;
    bool valid = false;
    if (gw < G) load_group(row_ptr, rows, gw, lane, r, valid, st, en, e0, e1);

    for (int g = gw; g < G; g += nw) {
        // Prefetch next group's row pointers so their latency overlaps this group's work.
        const int gn = g + nw;
        int nr = 0, nst = 0, nen = 0, ne0 = 0, ne1 = 0;
        bool nvalid = false;
        if (gn < G) load_group(row_ptr, rows, gn, lane, nr, nvalid, nst, nen, ne0, ne1);

        const bool longr = valid && (en - st) > GROUP;
        const bool anylong = __any_sync(0xffffffffu, longr);
        if (!anylong && aligned) {
            const int es = e0 & ~3;
            float acc = 0.f;
            for (int W = es; W < e1; W += CH) {
                const int i0 = W + 8 * lane;
                int cc[8];
                float vv[8];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int idx = i0 + 4 * h;
                    if (idx >= e0 && idx + 4 <= e1) {
                        const int4 c4 = *reinterpret_cast<const int4*>(col_idx + idx);
                        const float4 v4 = *reinterpret_cast<const float4*>(values + idx);
                        cc[4 * h + 0] = c4.x; cc[4 * h + 1] = c4.y; cc[4 * h + 2] = c4.z; cc[4 * h + 3] = c4.w;
                        vv[4 * h + 0] = v4.x; vv[4 * h + 1] = v4.y; vv[4 * h + 2] = v4.z; vv[4 * h + 3] = v4.w;
                    } else {
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int e = idx + j;
                            const bool ok = e >= e0 && e < e1;
                            cc[4 * h + j] = ok ? col_idx[e] : 0;
                            vv[4 * h + j] = ok ? values[e] : 0.f;
                        }
                    }
                }
                float xv[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int e = i0 + j;
                    const bool ok = e >= e0 && e < e1;
                    xv[j] = ok ? x[cc[j]] : 0.f;
                    const int k = 8 * lane + j;
                    sp[wid][k + (k >> 5)] = vv[j] * xv[j];
                }
                __syncwarp();
                if (valid) {
                    const int lo = max(st, W), hi = min(en, W + CH);
#pragma unroll 4
                    for (int e = lo; e < hi; ++e) {
                        const int q = e - W;
                        acc += sp[wid][q + (q >> 5)];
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

        r = nr; valid = nvalid; st = nst; en = nen; e0 = ne0; e1 = ne1;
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
    static int resident = 0;
    if (resident == 0) {
        int nb = 4;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, spmv_kernel, 256, 0);
        resident = (nb > 0 ? nb : 1) * 142;
    }
    cudaMemsetAsync(cnt, 0, 2 * sizeof(int), stream);
    const int groups = (rows + GROUP - 1) / GROUP;
    int grid = (groups + 7) / 8;
    if (grid > resident) grid = resident;
    if (grid < 1) grid = 1;
    spmv_kernel<<<grid, 256, 0, stream>>>(row_ptr, col_idx, values, x, y, rows);
    spmv_qa_kernel<<<142 * 6, 256, 0, stream>>>(row_ptr, col_idx, values, x, y);
    spmv_qb_kernel<<<142 * 4, 256, 0, stream>>>(row_ptr, col_idx, values, x, y);
}
