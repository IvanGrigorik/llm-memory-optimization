// Scatter-add via counting sort by row (no per-element atomics).
// scatter_add_kernel: cold rows (count <= SA_CH) summed by one warp each and stored once;
// hot rows (count > SA_CH) zeroed here, then accumulated by sa_hot with atomics per 256-entry chunk.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM = 128;  // row width
constexpr int SA_CH = 32;    // rows with more entries than this use the hot path

__global__ void sa_count(const int* __restrict__ index, int* __restrict__ cnt, long long n) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    bool valid = i < n;
    int row = valid ? index[i] : 0;
    unsigned m = __ballot_sync(0xffffffffu, valid);
    if (!valid) return;
    unsigned same = __match_any_sync(m, row);
    int lane = threadIdx.x & 31;
    int leader = __ffs(same) - 1;
    if (lane == leader) atomicAdd(&cnt[row], __popc(same));
}

__global__ void sa_fill(const int* __restrict__ index, const int* __restrict__ cnt, int* __restrict__ cur,
                        int* __restrict__ si, int* __restrict__ srow, long long n) {
    long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    bool valid = i < n;
    int row = valid ? index[i] : 0;
    unsigned m = __ballot_sync(0xffffffffu, valid);
    if (!valid) return;
    unsigned same = __match_any_sync(m, row);
    int lane = threadIdx.x & 31;
    int leader = __ffs(same) - 1;
    int base = 0;
    if (lane == leader) base = atomicAdd(&cur[row], __popc(same));
    base = __shfl_sync(m, base, leader);
    int pos = base + __popc(same & ((1u << lane) - 1u));
    bool hot = cnt[row] > SA_CH;
    si[pos] = static_cast<int>(i);
    srow[pos] = hot ? row : -1;
}

// exclusive scan, stage 1: per 1024-element block, block-local exclusive prefix to cur, block total to bsum
__global__ void sa_scan1(const int* __restrict__ cnt, int* __restrict__ cur, int* __restrict__ bsum, int num_rows) {
    __shared__ int ws[8];
    int t = threadIdx.x, lane = t & 31, w = t >> 5;
    long long base = static_cast<long long>(blockIdx.x) * 1024 + t * 4;
    int v[4];
    int tot = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        long long e = base + k;
        v[k] = e < num_rows ? cnt[e] : 0;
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
        if (e < num_rows) cur[e] = run;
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
__global__ void sa_scan3(int* __restrict__ cur, const int* __restrict__ bsum, int num_rows) {
    int add = bsum[blockIdx.x];
    long long base = static_cast<long long>(blockIdx.x) * 1024 + threadIdx.x * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        long long e = base + k;
        if (e < num_rows) cur[e] += add;
    }
}

// main kernel: one warp per row. Cold rows are summed and stored once; hot rows are zeroed here.
__global__ void scatter_add_kernel(const float* __restrict__ grad, const int* __restrict__ si,
                                   const int* __restrict__ cnt, const int* __restrict__ cur,
                                   float* __restrict__ table, int num_rows) {
    int lane = threadIdx.x & 31;
    long long r = static_cast<long long>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= num_rows) return;
    int c = cnt[r];
    float4* out = reinterpret_cast<float4*>(table + static_cast<size_t>(r) * SA_DIM) + lane;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    if (c > SA_CH) {
        *out = acc;
        return;
    }
    int start = cur[r] - c;
    int ri = lane < c ? si[start + lane] : 0;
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

// one warp per 256 sorted positions; hot-row runs are flushed with atomics (4 per lane per run)
__global__ void sa_hot(const float* __restrict__ grad, const int* __restrict__ si, const int* __restrict__ srow,
                       float* __restrict__ table, long long n) {
    int lane = threadIdx.x & 31;
    long long chunk = static_cast<long long>(blockIdx.x) * (blockDim.x >> 5) + (threadIdx.x >> 5);
    long long base = chunk * 256;
    if (base >= n) return;
    int cur = -1;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int b = 0; b < 256; b += 32) {
        long long pos = base + b + lane;
        int r_l = pos < n ? srow[pos] : -1;
        int i_l = pos < n ? si[pos] : 0;
        #pragma unroll
        for (int t0 = 0; t0 < 32; t0 += 8) {
            float v[8][4];
            int rr[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                rr[u] = __shfl_sync(0xffffffffu, r_l, t0 + u);
                int ii = __shfl_sync(0xffffffffu, i_l, t0 + u);
                bool ok = rr[u] >= 0;
                const float* p = grad + static_cast<size_t>(ok ? ii : 0) * SA_DIM + lane;
                #pragma unroll
                for (int k = 0; k < 4; ++k) v[u][k] = ok ? __ldg(p + 32 * k) : 0.f;
            }
            #pragma unroll
            for (int u = 0; u < 8; ++u) {
                if (rr[u] >= 0) {
                    if (rr[u] != cur) {
                        if (cur >= 0) {
                            float* o = table + static_cast<size_t>(cur) * SA_DIM + lane;
                            atomicAdd(o, a0);
                            atomicAdd(o + 32, a1);
                            atomicAdd(o + 64, a2);
                            atomicAdd(o + 96, a3);
                        }
                        cur = rr[u];
                        a0 = a1 = a2 = a3 = 0.f;
                    }
                    a0 += v[u][0]; a1 += v[u][1]; a2 += v[u][2]; a3 += v[u][3];
                }
            }
        }
    }
    if (cur >= 0) {
        float* o = table + static_cast<size_t>(cur) * SA_DIM + lane;
        atomicAdd(o, a0);
        atomicAdd(o + 32, a1);
        atomicAdd(o + 64, a2);
        atomicAdd(o + 96, a3);
    }
}

// device scratch buffers, each with its own capacity; grown on demand
struct SaBufs {
    int* cnt = nullptr;   long long cap_cnt = 0;
    int* cur = nullptr;   long long cap_cur = 0;
    int* bsum = nullptr;  long long cap_bsum = 0;
    int* si = nullptr;    long long cap_si = 0;
    int* srow = nullptr;  long long cap_srow = 0;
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
    const long long nb = (rows + 1023) / 1024;
    sa_grow(B.cnt, B.cap_cnt, rows);
    sa_grow(B.cur, B.cap_cur, rows);
    sa_grow(B.bsum, B.cap_bsum, nb);
    sa_grow(B.si, B.cap_si, n);
    sa_grow(B.srow, B.cap_srow, n);

    cudaMemsetAsync(B.cnt, 0, static_cast<size_t>(rows) * sizeof(int), stream);
    if (n > 0) {
        sa_count<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(index, B.cnt, n);
    }
    sa_scan1<<<static_cast<unsigned>(nb), 256, 0, stream>>>(B.cnt, B.cur, B.bsum, num_rows);
    sa_scan2<<<1, 1024, 0, stream>>>(B.bsum, static_cast<int>(nb));
    sa_scan3<<<static_cast<unsigned>(nb), 256, 0, stream>>>(B.cur, B.bsum, num_rows);
    if (n > 0) {
        sa_fill<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(index, B.cnt, B.cur, B.si, B.srow, n);
    }
    scatter_add_kernel<<<static_cast<unsigned>((rows + 7) / 8), 256, 0, stream>>>(grad, B.si, B.cnt, B.cur, table,
                                                                                 num_rows);
    if (n > 0) {
        long long chunks = (n + 255) / 256;
        sa_hot<<<static_cast<unsigned>((chunks + 7) / 8), 256, 0, stream>>>(grad, B.si, B.srow, table, n);
    }
}
