// Scatter-add via counting sort by row (no per-element atomics).
// Counters are split into 4 copies per row (copy = warp-group of 32 entries) to cut same-address
// atomic contention on hot rows. Copies of a row are contiguous in the scanned order.
// scatter_add_kernel: cold rows (count <= SA_CH) summed by one warp each and stored once;
// hot rows (count > SA_CH) zeroed here, then accumulated by sa_hot with atomics per 256-entry chunk.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM = 128;  // row width
constexpr int SA_CH = 32;    // rows with more entries than this use the hot path
constexpr int SA_K = 4;      // counter copies per row

__global__ void sa_count(const int* __restrict__ index, int* __restrict__ cnt, long long n) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    bool valid = i < n;
    int key = valid ? index[i] * SA_K + (static_cast<int>(i >> 5) & (SA_K - 1)) : 0;
    unsigned m = __ballot_sync(0xffffffffu, valid);
    if (!valid) return;
    unsigned same = __match_any_sync(m, key);
    int lane = threadIdx.x & 31;
    int leader = __ffs(same) - 1;
    if (lane == leader) atomicAdd(&cnt[key], __popc(same));
}

// sp[pos] = {entry index, row if hot else -1}
__global__ void sa_fill(const int* __restrict__ index, const int* __restrict__ cnt, int* __restrict__ cur,
                        int2* __restrict__ sp, long long n) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    bool valid = i < n;
    int key = valid ? index[i] * SA_K + (static_cast<int>(i >> 5) & (SA_K - 1)) : 0;
    unsigned m = __ballot_sync(0xffffffffu, valid);
    if (!valid) return;
    unsigned same = __match_any_sync(m, key);
    int lane = threadIdx.x & 31;
    int leader = __ffs(same) - 1;
    int base = 0;
    if (lane == leader) base = atomicAdd(&cur[key], __popc(same));
    base = __shfl_sync(m, base, leader);
    int pos = base + __popc(same & ((1u << lane) - 1u));
    int row = key / SA_K;
    int4 q = reinterpret_cast<const int4*>(cnt)[row];
    bool hot = (q.x + q.y + q.z + q.w) > SA_CH;
    sp[pos] = make_int2(static_cast<int>(i), hot ? row : -1);
}

// exclusive scan, stage 1: per 1024-element block, block-local exclusive prefix to cur, block total to bsum
__global__ void sa_scan1(const int* __restrict__ cnt, int* __restrict__ cur, int* __restrict__ bsum, int num_elems) {
    __shared__ int ws[8];
    int t = threadIdx.x, lane = t & 31, w = t >> 5;
    long long base = static_cast<long long>(blockIdx.x) * 1024 + t * 4;
    int v[4];
    int tot = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        long long e = base + k;
        v[k] = e < num_elems ? cnt[e] : 0;
        tot += v[k];
    }
    int incl = tot;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        int y = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += y;
    }
    if (lane == 31) ws[w] = incl;
    __syncthreads();
    if (w == 0) {
        int x = lane < 8 ? ws[lane] : 0;
        int xi = x;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int y = __shfl_up_sync(0xffffffffu, xi, o);
            if (lane >= o) xi += y;
        }
        if (lane < 8) ws[lane] = xi - x;
    }
    __syncthreads();
    int run = (incl - tot) + ws[w];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        long long e = base + k;
        if (e < num_elems) cur[e] = run;
        run += v[k];
    }
    if (t == 255) bsum[blockIdx.x] = run;
}

// exclusive scan, stage 2: single block over block totals
__global__ void sa_scan2(int* __restrict__ bsum, int nb) {
    __shared__ int ws[32];
    __shared__ int wtot;
    int t = threadIdx.x, lane = t & 31, w = t >> 5;
    int carry = 0;
    for (int b0 = 0; b0 < nb; b0 += 1024) {
        int e = b0 + t;
        int x = e < nb ? bsum[e] : 0;
        int inc = x;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int y = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += y;
        }
        if (lane == 31) ws[w] = inc;
        __syncthreads();
        if (w == 0) {
            int v = ws[lane];
            int vi = v;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                int y = __shfl_up_sync(0xffffffffu, vi, o);
                if (lane >= o) vi += y;
            }
            ws[lane] = vi - v;
            if (lane == 31) wtot = vi;
        }
        __syncthreads();
        int excl = inc - x + ws[w] + carry;
        if (e < nb) bsum[e] = excl;
        carry += wtot;
        __syncthreads();
    }
}

// exclusive scan, stage 3: add block offsets
__global__ void sa_scan3(int* __restrict__ cur, const int* __restrict__ bsum, int num_elems) {
    int add = bsum[blockIdx.x];
    long long base = static_cast<long long>(blockIdx.x) * 1024 + threadIdx.x * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        long long e = base + k;
        if (e < num_elems) cur[e] += add;
    }
}

// main kernel: one warp per row. Cold rows are summed and stored once; hot rows are zeroed here.
__global__ void scatter_add_kernel(const float* __restrict__ grad, const int2* __restrict__ sp,
                                   const int* __restrict__ cnt, const int* __restrict__ cur,
                                   float* __restrict__ table, int num_rows) {
    int lane = threadIdx.x & 31;
    long long r = static_cast<long long>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= num_rows) return;
    int4 q = reinterpret_cast<const int4*>(cnt)[r];
    int c = q.x + q.y + q.z + q.w;
    float4* out = reinterpret_cast<float4*>(table + static_cast<size_t>(r) * SA_DIM) + lane;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    if (c > SA_CH) {
        *out = acc;
        return;
    }
    int4 cu = reinterpret_cast<const int4*>(cur)[r];
    int start = cu.x - q.x;  // copies of a row are contiguous: row starts at copy 0's offset
    int ri = lane < c ? sp[start + lane].x : 0;
    for (int t = 0; t < c; t += 4) {
        float4 g[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int tt = t + u;
            int src = tt < c ? tt : 0;
            int ii = __shfl_sync(0xffffffffu, ri, src);
            if (tt < c) {
                g[u] = *(reinterpret_cast<const float4*>(grad + static_cast<size_t>(ii) * SA_DIM) + lane);
            } else {
                g[u] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            acc.x += g[u].x; acc.y += g[u].y; acc.z += g[u].z; acc.w += g[u].w;
        }
    }
    *out = acc;
}

__device__ __forceinline__ void sa_flush(float* __restrict__ table, int row, int lane, const float4& a) {
    float* o = table + static_cast<size_t>(row) * SA_DIM + 4 * lane;
    atomicAdd(o + 0, a.x);
    atomicAdd(o + 1, a.y);
    atomicAdd(o + 2, a.z);
    atomicAdd(o + 3, a.w);
}

// one warp per 256 sorted positions; hot-row runs flushed with atomics (4 per lane per run)
__global__ void sa_hot(const float* __restrict__ grad, const int2* __restrict__ sp,
                       float* __restrict__ table, long long n) {
    int lane = threadIdx.x & 31;
    long long chunk = static_cast<long long>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    long long base = chunk * 256;
    if (base >= n) return;
    int cur = -1;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (int b = 0; b < 256; b += 32) {
        long long pos = base + b + lane;
        int2 e = pos < n ? sp[pos] : make_int2(0, -1);
        int r_l = e.y;
        int i_l = e.x;
        #pragma unroll
        for (int t0 = 0; t0 < 32; t0 += 8) {
            float4 v[8];
            int rr[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                rr[u] = __shfl_sync(0xffffffffu, r_l, t0 + u);
                int ii = __shfl_sync(0xffffffffu, i_l, t0 + u);
                bool ok = rr[u] >= 0;
                const float4* p = reinterpret_cast<const float4*>(grad + static_cast<size_t>(ok ? ii : 0) * SA_DIM) + lane;
                v[u] = ok ? __ldg(p) : make_float4(0.f, 0.f, 0.f, 0.f);
            }
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (rr[u] >= 0) {
                    if (rr[u] != cur) {
                        if (cur >= 0) sa_flush(table, cur, lane, acc);
                        cur = rr[u];
                        acc = make_float4(0.f, 0.f, 0.f, 0.f);
                    }
                    acc.x += v[u].x; acc.y += v[u].y; acc.z += v[u].z; acc.w += v[u].w;
                }
            }
        }
    }
    if (cur >= 0) sa_flush(table, cur, lane, acc);
}

// device scratch buffers, each with its own capacity; grown on demand
struct SaBufs {
    int* cnt = nullptr;   long long cap_cnt = 0;
    int* cur = nullptr;   long long cap_cur = 0;
    int* bsum = nullptr;  long long cap_bsum = 0;
    int* sp = nullptr;    long long cap_sp = 0;
};

inline SaBufs& sa_bufs() {
    static SaBufs b;
    return b;
}

inline void sa_grow(int*& p, long long& cap, long long need) {
    if (need < 1) need = 1;
    if (cap < need) {
        if (p) cudaFree(p);
        p = nullptr;
        cudaMalloc(&p, static_cast<size_t>(need) * sizeof(int));
        cap = need;
    }
}

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n, int num_rows,
                               cudaStream_t stream) {
    SaBufs& B = sa_bufs();
    const long long rows = num_rows;
    const long long KR = rows * SA_K;  // number of counter slots
    const long long nb = (KR + 1023) / 1024;
    sa_grow(B.cnt, B.cap_cnt, KR);
    sa_grow(B.cur, B.cap_cur, KR);
    sa_grow(B.bsum, B.cap_bsum, nb);
    sa_grow(B.sp, B.cap_sp, 2 * n);

    int2* sp = reinterpret_cast<int2*>(B.sp);
    cudaMemsetAsync(B.cnt, 0, static_cast<size_t>(KR) * sizeof(int), stream);
    if (n > 0) {
        sa_count<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(index, B.cnt, n);
    }
    sa_scan1<<<static_cast<unsigned>(nb), 256, 0, stream>>>(B.cnt, B.cur, B.bsum, static_cast<int>(KR));
    sa_scan2<<<1, 1024, 0, stream>>>(B.bsum, static_cast<int>(nb));
    sa_scan3<<<static_cast<unsigned>(nb), 256, 0, stream>>>(B.cur, B.bsum, static_cast<int>(KR));
    if (n > 0) {
        sa_fill<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(index, B.cnt, B.cur, sp, n);
    }
    scatter_add_kernel<<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(grad, sp, B.cnt, B.cur, table,
                                                                                 num_rows);
    if (n > 0) {
        long long chunks = (n + 255) / 256;
        sa_hot<<<static_cast<unsigned>((chunks + 7) / 8), 256, 0, stream>>>(grad, sp, table, n);
    }
}
