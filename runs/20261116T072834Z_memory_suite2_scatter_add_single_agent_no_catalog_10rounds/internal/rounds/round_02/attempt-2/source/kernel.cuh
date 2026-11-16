// Scatter-add via counting sort. The prefix scan is now a SINGLE-BLOCK kernel (no block-sum chain),
// so starts[]/cursor[] come from one obviously-correct scan. Reduce = one warp per table row.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

constexpr int SA_DIM = 128;
constexpr int SA_BLOCK = 256;        // 8 warps / block, one warp per table row
constexpr int SA_SCAN_BLOCK = 1024;

// ---------------------------------------------------------------- fallback (unaligned pointers)
__global__ void sa_atomic_fallback_kernel(const float* __restrict__ grad, const int* __restrict__ index,
                                          float* __restrict__ table, long long n) {
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n * SA_DIM; i += stride) {
        long long row = i / SA_DIM;
        int d = (int)(i - row * SA_DIM);
        atomicAdd(&table[(size_t)index[row] * SA_DIM + d], grad[i]);
    }
}

// ---------------------------------------------------------------- 1: histogram of row ids
__global__ void sa_count_kernel(const int* __restrict__ index, int* __restrict__ counts, long long n) {
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        atomicAdd(&counts[index[i]], 1);
}

// ---------------------------------------------------------------- 2: whole exclusive scan in one block
__global__ void sa_scan_all_kernel(const int* __restrict__ counts, int* __restrict__ starts,
                                   int* __restrict__ cursor, int num_rows, long long n) {
    __shared__ int tmp[SA_SCAN_BLOCK];
    __shared__ int carry_s;
    const int t = threadIdx.x;
    const int bd = SA_SCAN_BLOCK;
    if (t == 0) carry_s = 0;
    __syncthreads();
    for (int base = 0; base < num_rows; base += bd * 4) {
        const int i0 = base + t, i1 = i0 + bd, i2 = i1 + bd, i3 = i2 + bd;
        const int c0 = (i0 < num_rows) ? counts[i0] : 0;
        const int c1 = (i1 < num_rows) ? counts[i1] : 0;
        const int c2 = (i2 < num_rows) ? counts[i2] : 0;
        const int c3 = (i3 < num_rows) ? counts[i3] : 0;
        const int s = c0 + c1 + c2 + c3;
        tmp[t] = s;
        __syncthreads();
        for (int o = 1; o < bd; o <<= 1) {
            const int x = (t >= o) ? tmp[t - o] : 0;
            __syncthreads();
            tmp[t] += x;
            __syncthreads();
        }
        int off = tmp[t] - s + carry_s;
        if (i0 < num_rows) { starts[i0] = off; cursor[i0] = off; } off += c0;
        if (i1 < num_rows) { starts[i1] = off; cursor[i1] = off; } off += c1;
        if (i2 < num_rows) { starts[i2] = off; cursor[i2] = off; } off += c2;
        if (i3 < num_rows) { starts[i3] = off; cursor[i3] = off; }
        __syncthreads();
        if (t == 0) carry_s += tmp[bd - 1];
        __syncthreads();
    }
    if (t == 0) starts[num_rows] = (int)n;
}

// ---------------------------------------------------------------- 3: bucket the row ids
__global__ void sa_scatter_kernel(const int* __restrict__ index, int* __restrict__ cursor,
                                  int* __restrict__ sorted, long long n) {
    long long stride = (long long)gridDim.x * blockDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        int pos = atomicAdd(&cursor[index[i]], 1);
        sorted[pos] = (int)i;
    }
}

// ---------------------------------------------------------------- 4: main kernel - one warp per table row
__global__ void scatter_add_kernel(const int* __restrict__ starts, const int* __restrict__ sorted,
                                   const float* __restrict__ grad, float* __restrict__ table, int num_rows) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarp = blockDim.x >> 5;
    const float4* g4 = reinterpret_cast<const float4*>(grad);
    float4* t4 = reinterpret_cast<float4*>(table);
    for (int r = blockIdx.x * nwarp + wid; r < num_rows; r += gridDim.x * nwarp) {
        const int lo = starts[r], hi = starts[r + 1];
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        int k = lo;
        for (; k + 7 < hi; k += 8) {
            float4 v[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) v[u] = g4[(size_t)sorted[k + u] * (SA_DIM / 4) + lane];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                acc.x += v[u].x; acc.y += v[u].y; acc.z += v[u].z; acc.w += v[u].w;
            }
        }
        for (; k < hi; ++k) {
            float4 v = g4[(size_t)sorted[k] * (SA_DIM / 4) + lane];
            acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
        }
        t4[(size_t)r * (SA_DIM / 4) + lane] = acc;
    }
}

// ---------------------------------------------------------------- host side
static int* g_sa_scratch = nullptr;
static size_t g_sa_cap = 0;

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n, int num_rows,
                               cudaStream_t stream) {
    if (num_rows <= 0) return;

    const bool aligned = ((reinterpret_cast<uintptr_t>(grad) | reinterpret_cast<uintptr_t>(table)) & 15u) == 0u;
    if (!aligned) {
        cudaMemsetAsync(table, 0, (size_t)num_rows * SA_DIM * sizeof(float), stream);
        long long total = n * SA_DIM;
        long long g = (total + 255) / 256;
        unsigned grid = (unsigned)(g > 262144 ? 262144 : (g < 1 ? 1 : g));
        sa_atomic_fallback_kernel<<<grid, 256, 0, stream>>>(grad, index, table, n);
        return;
    }

    const size_t nrows1 = (size_t)num_rows + 1;
    const size_t nint = nrows1 /*counts*/ + nrows1 /*starts*/ + nrows1 /*cursor*/ + (size_t)n /*sorted*/;

    if (nint > g_sa_cap) {
        if (g_sa_scratch) { cudaFree(g_sa_scratch); g_sa_scratch = nullptr; g_sa_cap = 0; }
        size_t want = nint + (nint >> 2) + 4096;
        void* p = nullptr;
        if (cudaMalloc(&p, want * sizeof(int)) == cudaSuccess && p != nullptr) {
            g_sa_scratch = reinterpret_cast<int*>(p);
            g_sa_cap = want;
        } else {
            cudaMemsetAsync(table, 0, (size_t)num_rows * SA_DIM * sizeof(float), stream);
            long long total = n * SA_DIM;
            long long g = (total + 255) / 256;
            unsigned grid = (unsigned)(g > 262144 ? 262144 : (g < 1 ? 1 : g));
            sa_atomic_fallback_kernel<<<grid, 256, 0, stream>>>(grad, index, table, n);
            return;
        }
    }

    int* counts = g_sa_scratch;
    int* starts = counts + nrows1;
    int* cursor = starts + nrows1;
    int* sorted = cursor + nrows1;

    cudaMemsetAsync(counts, 0, nrows1 * sizeof(int), stream);

    if (n > 0) {
        long long cg = (n + 255) / 256;
        unsigned cgrid = (unsigned)(cg > 65535 ? 65535 : cg);
        sa_count_kernel<<<cgrid, 256, 0, stream>>>(index, counts, n);
    }

    sa_scan_all_kernel<<<1, SA_SCAN_BLOCK, 0, stream>>>(counts, starts, cursor, num_rows, n);

    if (n > 0) {
        long long sg = (n + 255) / 256;
        unsigned sgrid = (unsigned)(sg > 65535 ? 65535 : sg);
        sa_scatter_kernel<<<sgrid, 256, 0, stream>>>(index, cursor, sorted, n);
    }

    {
        long long rg = ((long long)num_rows + SA_BLOCK / 32 - 1) / (SA_BLOCK / 32);
        unsigned rgrid = (unsigned)(rg > 65535 ? 65535 : rg);
        scatter_add_kernel<<<rgrid, SA_BLOCK, 0, stream>>>(starts, sorted, grad, table, num_rows);
    }
}
