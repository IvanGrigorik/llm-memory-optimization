// Scatter-add via counting sort: histogram -> prefix sum -> bucket ids -> one warp reduces one table row.
// No table memset, no float atomics, no hot/cold split: every row is written exactly once.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

constexpr int SA_DIM = 128;          // row width in floats
constexpr int SA_BLOCK = 256;        // 8 warps / block, one warp per table row
constexpr int SA_SCAN_BLOCK = 1024;
constexpr int SA_SCAN_TILE = SA_SCAN_BLOCK * 4;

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

// ---------------------------------------------------------------- 2a: per-block sums of counts
__global__ void sa_scan_blocks_kernel(const int* __restrict__ counts, int* __restrict__ block_sums, int num_rows) {
    const int t = threadIdx.x, bd = blockDim.x;
    const int base = blockIdx.x * (bd * 4);
    int s = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int i = base + k * bd + t;
        if (i < num_rows) s += counts[i];
    }
    __shared__ int sh[SA_SCAN_BLOCK / 32];
    int lane = t & 31, wid = t >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) sh[wid] = s;
    __syncthreads();
    if (wid == 0) {
        int nw = bd >> 5;
        int v = (lane < nw) ? sh[lane] : 0;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (lane == 0) block_sums[blockIdx.x] = v;
    }
}

// ---------------------------------------------------------------- 2b: exclusive scan of block sums (single warp)
__global__ void sa_scan_sums_kernel(int* __restrict__ block_sums, int nblocks) {
    const int lane = threadIdx.x & 31;
    int carry = 0;
    for (int base = 0; base < nblocks; base += 1024) {
        const int lo = base + lane * 32;
        int v[32];
        int s = 0;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            int idx = lo + k;
            v[k] = (idx < nblocks) ? block_sums[idx] : 0;
            s += v[k];
        }
        int x = s;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int y = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += y;
        }
        int total = __shfl_sync(0xffffffffu, x, 31);
        int excl = x - s + carry;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            int idx = lo + k;
            if (idx < nblocks) block_sums[idx] = excl;
            excl += v[k];
        }
        carry += total;
    }
}

// ---------------------------------------------------------------- 2c: final scan -> starts[] and cursor[]
__global__ void sa_scan_final_kernel(const int* __restrict__ counts, int* __restrict__ starts,
                                     int* __restrict__ cursor, const int* __restrict__ block_sums,
                                     int num_rows, long long n) {
    const int t = threadIdx.x, bd = blockDim.x;
    const int base = blockIdx.x * (bd * 4);
    int i0 = base + t, i1 = i0 + bd, i2 = i1 + bd, i3 = i2 + bd;
    int c0 = (i0 < num_rows) ? counts[i0] : 0;
    int c1 = (i1 < num_rows) ? counts[i1] : 0;
    int c2 = (i2 < num_rows) ? counts[i2] : 0;
    int c3 = (i3 < num_rows) ? counts[i3] : 0;
    int s = c0 + c1 + c2 + c3;
    __shared__ int tmp[SA_SCAN_BLOCK];
    tmp[t] = s;
    __syncthreads();
    for (int o = 1; o < SA_SCAN_BLOCK; o <<= 1) {
        int x = (t >= o) ? tmp[t - o] : 0;
        __syncthreads();
        tmp[t] += x;
        __syncthreads();
    }
    int off = tmp[t] - s + block_sums[blockIdx.x];
    if (i0 < num_rows) { starts[i0] = off; cursor[i0] = off; } off += c0;
    if (i1 < num_rows) { starts[i1] = off; cursor[i1] = off; } off += c1;
    if (i2 < num_rows) { starts[i2] = off; cursor[i2] = off; } off += c2;
    if (i3 < num_rows) { starts[i3] = off; cursor[i3] = off; }
    if (blockIdx.x == 0 && t == 0) starts[num_rows] = (int)n;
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
    const size_t nscan = (nrows1 + SA_SCAN_TILE - 1) / SA_SCAN_TILE;
    const size_t nint = nrows1 /*counts*/ + nrows1 /*starts*/ + nrows1 /*cursor*/ +
                        (size_t)n /*sorted*/ + 1 /*num_hot unused*/ + nscan;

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
    int* block_sums = sorted + (size_t)n + 1;

    cudaMemsetAsync(counts, 0, nrows1 * sizeof(int), stream);

    if (n > 0) {
        long long cg = (n + 255) / 256;
        unsigned cgrid = (unsigned)(cg > 65535 ? 65535 : cg);
        sa_count_kernel<<<cgrid, 256, 0, stream>>>(index, counts, n);
    }

    sa_scan_blocks_kernel<<<(unsigned)nscan, SA_SCAN_BLOCK, 0, stream>>>(counts, block_sums, num_rows);
    sa_scan_sums_kernel<<<1, 32, 0, stream>>>(block_sums, (int)nscan);
    sa_scan_final_kernel<<<(unsigned)nscan, SA_SCAN_BLOCK, 0, stream>>>(counts, starts, cursor, block_sums,
                                                                       num_rows, n);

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
