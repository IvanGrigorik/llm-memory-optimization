// Scatter-add via counting sort. Round 10: the table write is split into a pure-write stream (empty rows get
// zeros from a dedicated kernel) and a read-dominated stream (cold reduce only touches non-empty rows).
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

constexpr int SA_DIM = 128;
constexpr int SA_CHUNK = 1024;
constexpr int SA_BLOCK = 256;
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

// ---------------------------------------------------------------- 1: histogram (int4 loads, warp-aggregated atomics)
__global__ void sa_count_kernel(const int* __restrict__ index, int* __restrict__ counts, long long n, long long n4) {
    const int lane = threadIdx.x & 31;
    const long long stride = (long long)gridDim.x * blockDim.x;
    const int4* i4 = reinterpret_cast<const int4*>(index);
    const long long n4pad = ((n4 + 31) / 32) * 32;
    for (long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x; j < n4pad; j += stride) {
        const bool ok = (j < n4);
        const int4 v = ok ? i4[j] : make_int4(-1, -1, -1, -1);
        const int r[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const unsigned mask = __match_any_sync(0xffffffffu, r[u]);
            if (ok && lane == (__ffs(mask) - 1)) atomicAdd(&counts[r[u]], __popc(mask));
        }
    }
    for (long long i = (n4 << 2) + (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        atomicAdd(&counts[index[i]], 1);
}

// ---------------------------------------------------------------- 2a: per-block sums (4 contiguous rows / thread)
__global__ void sa_scan_blocks_kernel(const int* __restrict__ counts, int* __restrict__ block_sums, int num_rows) {
    const int t = threadIdx.x, bd = blockDim.x;
    const int i0 = blockIdx.x * (bd * 4) + t * 4;
    int s = 0;
    if (i0 + 3 < num_rows) {
        const int4 v = *reinterpret_cast<const int4*>(counts + i0);
        s = v.x + v.y + v.z + v.w;
    } else {
        for (int u = 0; u < 4; ++u) {
            const int i = i0 + u;
            if (i < num_rows) s += counts[i];
        }
    }
    __shared__ int sh[SA_SCAN_BLOCK / 32];
    const int lane = t & 31, wid = t >> 5;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) sh[wid] = s;
    __syncthreads();
    if (wid == 0) {
        const int nw = bd >> 5;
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
            const int idx = lo + k;
            v[k] = (idx < nblocks) ? block_sums[idx] : 0;
            s += v[k];
        }
        int x = s;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, x, o);
            if (lane >= o) x += y;
        }
        const int total = __shfl_sync(0xffffffffu, x, 31);
        int excl = x - s + carry;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const int idx = lo + k;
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
    const int i0 = blockIdx.x * (bd * 4) + t * 4;
    int c0, c1, c2, c3;
    if (i0 + 3 < num_rows) {
        const int4 v = *reinterpret_cast<const int4*>(counts + i0);
        c0 = v.x; c1 = v.y; c2 = v.z; c3 = v.w;
    } else {
        c0 = (i0 + 0 < num_rows) ? counts[i0 + 0] : 0;
        c1 = (i0 + 1 < num_rows) ? counts[i0 + 1] : 0;
        c2 = (i0 + 2 < num_rows) ? counts[i0 + 2] : 0;
        c3 = (i0 + 3 < num_rows) ? counts[i0 + 3] : 0;
    }
    const int s = c0 + c1 + c2 + c3;
    __shared__ int tmp[SA_SCAN_BLOCK];
    tmp[t] = s;
    __syncthreads();
    for (int o = 1; o < bd; o <<= 1) {
        const int x = (t >= o) ? tmp[t - o] : 0;
        __syncthreads();
        tmp[t] += x;
        __syncthreads();
    }
    int off = tmp[t] - s + block_sums[blockIdx.x];
    if (i0 + 0 < num_rows) { starts[i0 + 0] = off; cursor[i0 + 0] = off; } off += c0;
    if (i0 + 1 < num_rows) { starts[i0 + 1] = off; cursor[i0 + 1] = off; } off += c1;
    if (i0 + 2 < num_rows) { starts[i0 + 2] = off; cursor[i0 + 2] = off; } off += c2;
    if (i0 + 3 < num_rows) { starts[i0 + 3] = off; cursor[i0 + 3] = off; }
    if (blockIdx.x == 0 && t == 0) starts[num_rows] = (int)n;
}

// ---------------------------------------------------------------- 3: bucket the row ids (int4 loads, warp tickets)
__global__ void sa_scatter_kernel(const int* __restrict__ index, int* __restrict__ cursor,
                                  int* __restrict__ sorted, long long n, long long n4) {
    const int lane = threadIdx.x & 31;
    const long long stride = (long long)gridDim.x * blockDim.x;
    const int4* i4 = reinterpret_cast<const int4*>(index);
    const long long n4pad = ((n4 + 31) / 32) * 32;
    for (long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x; j < n4pad; j += stride) {
        const bool ok = (j < n4);
        const int4 v = ok ? i4[j] : make_int4(-1, -1, -1, -1);
        const int r[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const unsigned mask = __match_any_sync(0xffffffffu, r[u]);
            const int leader = __ffs(mask) - 1;
            const int rank = __popc(mask & ((1u << lane) - 1u));
            int base = 0;
            if (ok && lane == leader) base = atomicAdd(&cursor[r[u]], __popc(mask));
            base = __shfl_sync(0xffffffffu, base, leader);
            if (ok) sorted[base + rank] = (int)(j * 4 + u);
        }
    }
    for (long long i = (n4 << 2) + (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        const int pos = atomicAdd(&cursor[index[i]], 1);
        sorted[pos] = (int)i;
    }
}

// ---------------------------------------------------------------- 4: list + zero the hot rows
__global__ void sa_hotlist_kernel(const int* __restrict__ counts, int num_rows, int* __restrict__ hot_rows,
                                  int* __restrict__ num_hot, float* __restrict__ table) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarp = blockDim.x >> 5;
    for (int r = blockIdx.x * nwarp + wid; r < num_rows; r += gridDim.x * nwarp) {
        if (counts[r] > SA_CHUNK) {
            int h = 0;
            if (lane == 0) h = atomicAdd(num_hot, 1);
            h = __shfl_sync(0xffffffffu, h, 0);
            if (lane == 0) hot_rows[h] = r;
            reinterpret_cast<float4*>(table)[(size_t)r * (SA_DIM / 4) + lane] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
}

// ---------------------------------------------------------------- 5: pure-write stream - empty rows get zeros
__global__ void sa_zero_empty_kernel(const int* __restrict__ starts, float* __restrict__ table, int num_rows) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarp = blockDim.x >> 5;
    float4* t4 = reinterpret_cast<float4*>(table);
    for (int r = blockIdx.x * nwarp + wid; r < num_rows; r += gridDim.x * nwarp) {
        if (starts[r + 1] != starts[r]) continue;   // only untouched rows
        t4[(size_t)r * (SA_DIM / 4) + lane] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
}

// ---------------------------------------------------------------- 6: main kernel - non-empty cold rows, final store
__global__ void scatter_add_kernel(const int* __restrict__ starts, const int* __restrict__ sorted,
                                   const float* __restrict__ grad, float* __restrict__ table, int num_rows) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarp = blockDim.x >> 5;
    const float4* g4 = reinterpret_cast<const float4*>(grad);
    float4* t4 = reinterpret_cast<float4*>(table);
    for (int r = blockIdx.x * nwarp + wid; r < num_rows; r += gridDim.x * nwarp) {
        const int lo = starts[r], hi = starts[r + 1];
        const int c = hi - lo;
        if (c == 0) continue;               // empty row: sa_zero_empty_kernel
        if (c > SA_CHUNK) continue;         // hot row: sa_reduce_hot_kernel
        float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
        int k = lo;
        for (; k + 3 < hi; k += 4) {
            const float4 a = g4[(size_t)sorted[k + 0] * (SA_DIM / 4) + lane];
            const float4 b = g4[(size_t)sorted[k + 1] * (SA_DIM / 4) + lane];
            const float4 c4 = g4[(size_t)sorted[k + 2] * (SA_DIM / 4) + lane];
            const float4 d = g4[(size_t)sorted[k + 3] * (SA_DIM / 4) + lane];
            acc.x += a.x + b.x + c4.x + d.x;
            acc.y += a.y + b.y + c4.y + d.y;
            acc.z += a.z + b.z + c4.z + d.z;
            acc.w += a.w + b.w + c4.w + d.w;
        }
        for (; k < hi; ++k) {
            const float4 a = g4[(size_t)sorted[k] * (SA_DIM / 4) + lane];
            acc.x += a.x; acc.y += a.y; acc.z += a.z; acc.w += a.w;
        }
        t4[(size_t)r * (SA_DIM / 4) + lane] = acc;
    }
}

// ---------------------------------------------------------------- 7: hot rows - chunked reduce, 4 loads in flight
__global__ void sa_reduce_hot_kernel(const int* __restrict__ starts, const int* __restrict__ sorted,
                                     const float* __restrict__ grad, float* __restrict__ table,
                                     const int* __restrict__ hot_rows, const int* __restrict__ num_hot, int max_hot) {
    int nh = *num_hot;
    if (nh > max_hot) nh = max_hot;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, nwarp = blockDim.x >> 5;
    const float4* g4 = reinterpret_cast<const float4*>(grad);
    for (int h = blockIdx.y; h < nh; h += gridDim.y) {
        const int r = hot_rows[h];
        const int lo = starts[r], hi = starts[r + 1];
        const int nchunks = (hi - lo + SA_CHUNK - 1) / SA_CHUNK;
        float* trow = table + (size_t)r * SA_DIM + lane * 4;
        for (int j = blockIdx.x; j < nchunks; j += gridDim.x) {
            const int a = lo + j * SA_CHUNK;
            int b = hi;
            if (a + SA_CHUNK < b) b = a + SA_CHUNK;
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
            int k = a + wid;
            for (; k + 3 * nwarp < b; k += 4 * nwarp) {
                const float4 x0 = g4[(size_t)sorted[k] * (SA_DIM / 4) + lane];
                const float4 x1 = g4[(size_t)sorted[k + nwarp] * (SA_DIM / 4) + lane];
                const float4 x2 = g4[(size_t)sorted[k + 2 * nwarp] * (SA_DIM / 4) + lane];
                const float4 x3 = g4[(size_t)sorted[k + 3 * nwarp] * (SA_DIM / 4) + lane];
                acc.x += x0.x + x1.x + x2.x + x3.x;
                acc.y += x0.y + x1.y + x2.y + x3.y;
                acc.z += x0.z + x1.z + x2.z + x3.z;
                acc.w += x0.w + x1.w + x2.w + x3.w;
            }
            for (; k < b; k += nwarp) {
                const float4 x = g4[(size_t)sorted[k] * (SA_DIM / 4) + lane];
                acc.x += x.x; acc.y += x.y; acc.z += x.z; acc.w += x.w;
            }
            atomicAdd(trow + 0, acc.x);
            atomicAdd(trow + 1, acc.y);
            atomicAdd(trow + 2, acc.z);
            atomicAdd(trow + 3, acc.w);
        }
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
    const long long n4 = ((reinterpret_cast<uintptr_t>(index) & 15u) == 0u) ? (n >> 2) : 0;

    const size_t nrows1 = (size_t)num_rows + 1;
    const size_t nscan = (nrows1 + SA_SCAN_TILE - 1) / SA_SCAN_TILE;
    const size_t max_hot = (size_t)(n / (SA_CHUNK + 1)) + 2;
    const size_t nint = nrows1 + 1 + nrows1 + nrows1 + (size_t)n + max_hot + nscan;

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
    int* num_hot = counts + nrows1;
    int* starts = num_hot + 1;
    int* cursor = starts + nrows1;
    int* sorted = cursor + nrows1;
    int* hot_rows = sorted + (size_t)n;
    int* block_sums = hot_rows + max_hot;

    cudaMemsetAsync(counts, 0, (nrows1 + 1) * sizeof(int), stream);

    if (n > 0) {
        long long cg = (n4 > 0 ? (n4 + 255) / 256 : (n + 255) / 256);
        unsigned cgrid = (unsigned)(cg > 65535 ? 65535 : cg);
        sa_count_kernel<<<cgrid, 256, 0, stream>>>(index, counts, n, n4);
    }

    sa_scan_blocks_kernel<<<(unsigned)nscan, SA_SCAN_BLOCK, 0, stream>>>(counts, block_sums, num_rows);
    sa_scan_sums_kernel<<<1, 32, 0, stream>>>(block_sums, (int)nscan);
    sa_scan_final_kernel<<<(unsigned)nscan, SA_SCAN_BLOCK, 0, stream>>>(counts, starts, cursor, block_sums,
                                                                       num_rows, n);

    if (n > 0) {
        long long sg = (n4 > 0 ? (n4 + 255) / 256 : (n + 255) / 256);
        unsigned sgrid = (unsigned)(sg > 65535 ? 65535 : sg);
        sa_scatter_kernel<<<sgrid, 256, 0, stream>>>(index, cursor, sorted, n, n4);
    }

    long long rg = ((long long)num_rows + SA_BLOCK / 32 - 1) / (SA_BLOCK / 32);
    unsigned rgrid = (unsigned)(rg > 65535 ? 65535 : rg);

    sa_hotlist_kernel<<<rgrid, SA_BLOCK, 0, stream>>>(counts, num_rows, hot_rows, num_hot, table);
    sa_zero_empty_kernel<<<rgrid, SA_BLOCK, 0, stream>>>(starts, table, num_rows);
    scatter_add_kernel<<<rgrid, SA_BLOCK, 0, stream>>>(starts, sorted, grad, table, num_rows);

    if (n > 0)
        sa_reduce_hot_kernel<<<dim3(256, 32), SA_BLOCK, 0, stream>>>(starts, sorted, grad, table, hot_rows,
                                                                   num_hot, (int)max_hot);
}
