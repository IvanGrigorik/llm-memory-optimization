#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

constexpr int SA_DIM = 128;
constexpr int SA_CH = 32;
constexpr int SA_MAXN = 4194304;
constexpr int SA_MAXROWS = 4194304;
constexpr int SA_HT = 128;
constexpr int SA_THREADS = 512;
constexpr size_t SA_SMEM_BYTES = SA_HT * SA_DIM * sizeof(float) + SA_HT * sizeof(int) + SA_HT * 2 * sizeof(unsigned long long);
constexpr int SA_SCAN_T = 1024;
constexpr int SA_SCAN_CHUNK = 4096;

static __device__ __align__(16) int g_cnt[SA_MAXROWS];
static __device__ __align__(16) int g_off[SA_MAXROWS];
static __device__ __align__(16) int g_bsum[SA_MAXROWS / SA_SCAN_CHUNK];
static __device__ __align__(16) int g_list[SA_MAXN];
static __device__ __align__(16) int g_hi[SA_MAXN];
static __device__ __align__(16) int g_hr[SA_MAXN];
static __device__ int g_hcount;

// Fallback for sizes beyond the static workspace: one atomic per element.
__global__ void sa_fallback_kernel(const float* __restrict__ grad, const int* __restrict__ index,
                                   float* __restrict__ table, long long n) {
    const long long total = n * SA_DIM;
    for (long long t = blockIdx.x * (long long)blockDim.x + threadIdx.x; t < total;
         t += (long long)gridDim.x * blockDim.x) {
        const long long i = t / SA_DIM;
        const int d = (int)(t % SA_DIM);
        atomicAdd(&table[(long long)index[i] * SA_DIM + d], grad[t]);
    }
}

// Count entries per row. VEC: each lane loads an int4 (4 indices); warp-aggregated atomics.
template <bool VEC>
__global__ void sa_count_kernel(const int* __restrict__ index, int* __restrict__ cnt, long long n) {
    const int lane = threadIdx.x & 31;
    const long long nwarps = (long long)gridDim.x * (blockDim.x >> 5);
    const long long gw = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (VEC) {
        const long long ng = n >> 2;
        const int4* idx4 = reinterpret_cast<const int4*>(index);
        for (long long b = gw * 32; b < ng; b += nwarps * 32) {
            const long long g = b + lane;
            const bool v = g < ng;
            const int4 q = v ? idx4[g] : make_int4(-1, -1, -1, -1);
            const int ks[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int key = ks[s];
                const unsigned m = __match_any_sync(0xffffffffu, key);
                if (v && lane == __ffs(m) - 1) atomicAdd(&cnt[key], __popc(m));
            }
        }
        const long long tid = (long long)blockIdx.x * blockDim.x + threadIdx.x;
        const long long tstride = (long long)gridDim.x * blockDim.x;
        for (long long i = (ng << 2) + tid; i < n; i += tstride) atomicAdd(&cnt[index[i]], 1);
    } else {
        for (long long b = gw * 32; b < n; b += nwarps * 32) {
            const long long i = b + lane;
            const bool v = i < n;
            const int key = v ? index[i] : -1;
            const unsigned m = __match_any_sync(0xffffffffu, key);
            if (v && lane == __ffs(m) - 1) atomicAdd(&cnt[key], __popc(m));
        }
    }
}

__device__ __forceinline__ int sa_block_excl_scan(int v, int* wsum, int& total) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int x = v;
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += y;
    }
    if (lane == 31) wsum[wid] = x;
    __syncthreads();
    if (wid == 0) {
        int s = wsum[lane];
        for (int off = 1; off < 32; off <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, s, off);
            if (lane >= off) s += y;
        }
        wsum[lane] = s;
    }
    __syncthreads();
    total = wsum[31];
    return x - v + (wid ? wsum[wid - 1] : 0);
}

// Scan 1: per-chunk exclusive scan of light counts (rows with cnt <= SA_CH).
__global__ void __launch_bounds__(SA_SCAN_T) sa_scan1_kernel(const int* __restrict__ cnt, int* __restrict__ off,
                                                              int* __restrict__ bsum, int num_rows) {
    __shared__ int wsum[32];
    const int tid = threadIdx.x;
    const int base = blockIdx.x * SA_SCAN_CHUNK + tid * 4;
    int v[4];
    int s = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int r = base + j;
        const int c = (r < num_rows) ? cnt[r] : 0;
        v[j] = (c <= SA_CH) ? c : 0;
        s += v[j];
    }
    int total = 0;
    const int ex = sa_block_excl_scan(s, wsum, total);
    int run = ex;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int r = base + j;
        if (r < num_rows) off[r] = run;
        run += v[j];
    }
    if (tid == SA_SCAN_T - 1) bsum[blockIdx.x] = total;
}

// Scan 2+3: add the sum of all earlier chunks to each chunk.
__global__ void __launch_bounds__(SA_SCAN_T) sa_scan3_kernel(int* __restrict__ off, const int* __restrict__ bsum,
                                                              int num_rows) {
    __shared__ int red[32];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    int p = 0;
    for (int k = tid; k < (int)blockIdx.x; k += SA_SCAN_T) p += bsum[k];
    for (int o = 16; o > 0; o >>= 1) p += __shfl_down_sync(0xffffffffu, p, o);
    if (lane == 0) red[wid] = p;
    __syncthreads();
    if (wid == 0) {
        int q = red[lane];
        for (int o = 16; o > 0; o >>= 1) q += __shfl_down_sync(0xffffffffu, q, o);
        if (lane == 0) red[0] = q;
    }
    __syncthreads();
    const int prefix = red[0];
    const int base = blockIdx.x * SA_SCAN_CHUNK + tid * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int r = base + j;
        if (r < num_rows) off[r] += prefix;
    }
}

// Fill: each thread handles 4 consecutive indices (int4 load when aligned).
// Light entries go into per-row CSR lists; heavy entries are compacted into a flat list.
__global__ void __launch_bounds__(512) sa_fill_kernel(const int* __restrict__ index, const int* __restrict__ cnt,
                                                      int* __restrict__ off, int* __restrict__ list,
                                                      int* __restrict__ hi, int* __restrict__ hr,
                                                      int* __restrict__ hcount, long long n, bool vec) {
    __shared__ int wt[16];
    __shared__ int sbase;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const long long base = ((long long)blockIdx.x * 512 + tid) * 4;
    int key[4];
    bool vl[4];
    if (vec && base + 4 <= n) {
        const int4 q = reinterpret_cast<const int4*>(index)[base >> 2];
        key[0] = q.x; key[1] = q.y; key[2] = q.z; key[3] = q.w;
#pragma unroll
        for (int k = 0; k < 4; ++k) vl[k] = true;
    } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const long long i = base + k;
            vl[k] = i < n;
            key[k] = vl[k] ? index[i] : 0;
        }
    }
    bool hv[4];
    int h = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        hv[k] = vl[k] && (cnt[key[k]] > SA_CH);
        h += hv[k] ? 1 : 0;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (vl[k] && !hv[k]) {
            const int pos = atomicAdd(&off[key[k]], 1);
            list[pos] = (int)(base + k);
        }
    }
    // Inclusive warp scan of per-thread heavy counts.
    int inc = h;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += y;
    }
    const int wpre = inc - h;
    if (lane == 31) wt[wid] = inc;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        for (int w = 0; w < 16; ++w) tot += wt[w];
        sbase = (tot > 0) ? atomicAdd(hcount, tot) : 0;
    }
    __syncthreads();
    if (h > 0) {
        int woff = 0;
        for (int w = 0; w < wid; ++w) woff += wt[w];
        int pos = sbase + woff + wpre;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (hv[k]) {
                hi[pos] = (int)(base + k);
                hr[pos] = key[k];
                ++pos;
            }
        }
    }
}

// Light rows (cnt <= SA_CH): one warp per row sums its grad rows and writes the table row with a plain store.
// Heavy and empty rows get zeros here; heavy rows are then accumulated by scatter_add_kernel.
__global__ void __launch_bounds__(256) sa_light_kernel(const float* __restrict__ grad, const int* __restrict__ list,
                                                       const int* __restrict__ cnt, const int* __restrict__ off,
                                                       float* __restrict__ table, int num_rows) {
    const int r = (blockIdx.x * 256 + threadIdx.x) >> 5;
    if (r >= num_rows) return;
    const int lane = threadIdx.x & 31;
    const float4* g4 = reinterpret_cast<const float4*>(grad);
    const int c0 = cnt[r];
    const int c = (c0 <= SA_CH) ? c0 : 0;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    if (c > 0) {
        const int s = off[r] - c0;
        int j = 0;
        for (; j + 4 <= c; j += 4) {
            const int i0 = list[s + j], i1 = list[s + j + 1], i2 = list[s + j + 2], i3 = list[s + j + 3];
            const float4 a = __ldg(g4 + (size_t)i0 * 32 + lane);
            const float4 b = __ldg(g4 + (size_t)i1 * 32 + lane);
            const float4 d = __ldg(g4 + (size_t)i2 * 32 + lane);
            const float4 e = __ldg(g4 + (size_t)i3 * 32 + lane);
            acc.x += (a.x + b.x) + (d.x + e.x);
            acc.y += (a.y + b.y) + (d.y + e.y);
            acc.z += (a.z + b.z) + (d.z + e.z);
            acc.w += (a.w + b.w) + (d.w + e.w);
        }
        for (; j < c; ++j) {
            const float4 a = __ldg(g4 + (size_t)list[s + j] * 32 + lane);
            acc.x += a.x;
            acc.y += a.y;
            acc.z += a.z;
            acc.w += a.w;
        }
    }
    reinterpret_cast<float4*>(table)[(size_t)r * 32 + lane] = acc;
}

// Heavy entries only: 128-entry tiles, bitmask leader merge, one scalar atomicAdd per column per leader.
__global__ void __launch_bounds__(SA_THREADS, 1)
scatter_add_kernel(const float* __restrict__ grad, const int* __restrict__ hi, const int* __restrict__ hr,
                   const int* __restrict__ hcount, float* __restrict__ table) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float4* s_grad = reinterpret_cast<float4*>(smem_raw);
    int4* s_key4 = reinterpret_cast<int4*>(smem_raw + SA_HT * SA_DIM * sizeof(float));
    int* s_key = reinterpret_cast<int*>(s_key4);
    unsigned long long* s_mask = reinterpret_cast<unsigned long long*>(
        smem_raw + SA_HT * SA_DIM * sizeof(float) + SA_HT * sizeof(int));

    const int tid = threadIdx.x;
    const int w = tid >> 5, lane = tid & 31;
    const int H = *hcount;
    const int t0 = blockIdx.x * SA_HT;
    if (t0 >= H) return;
    const int nvalid = (H - t0 < SA_HT) ? (H - t0) : SA_HT;
    const float4* g4 = reinterpret_cast<const float4*>(grad);

    // Warp w owns rows 8w..8w+7 so its row indices are two int4 broadcast loads.
    const int rb = 8 * w;
    const int4 ha = *reinterpret_cast<const int4*>(hi + t0 + rb);
    const int4 hb = *reinterpret_cast<const int4*>(hi + t0 + rb + 4);
    const int hv8[8] = {ha.x, ha.y, ha.z, ha.w, hb.x, hb.y, hb.z, hb.w};
    int gi[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) gi[k] = (rb + k < nvalid) ? hv8[k] : -1;
    if (tid < SA_HT) s_key[tid] = (tid < nvalid) ? hr[t0 + tid] : -1;
    float4 v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] = (gi[k] >= 0) ? __ldg(g4 + (size_t)gi[k] * 32 + lane) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) s_grad[(rb + k) * 32 + lane] = v[k];
    __syncthreads();

    if (tid < SA_HT) {
        unsigned long long lo = 0ull, hh = 0ull;
        if (tid < nvalid) {
            const int key = s_key[tid];
#pragma unroll
            for (int c = 0; c < SA_HT / 4; ++c) {
                const int4 q = s_key4[c];
                const unsigned bits = (unsigned)(q.x == key) | ((unsigned)(q.y == key) << 1) |
                                      ((unsigned)(q.z == key) << 2) | ((unsigned)(q.w == key) << 3);
                if (c < 16) lo |= static_cast<unsigned long long>(bits) << (4 * c);
                else        hh |= static_cast<unsigned long long>(bits) << (4 * (c - 16));
            }
            bool leader;
            if (tid < 64) leader = (lo & ((1ull << tid) - 1ull)) == 0ull;
            else          leader = (lo == 0ull) && ((hh & ((1ull << (tid - 64)) - 1ull)) == 0ull);
            if (!leader) { lo = 0ull; hh = 0ull; }
        }
        s_mask[2 * tid] = lo;
        s_mask[2 * tid + 1] = hh;
    }
    __syncthreads();

    const float* gs = reinterpret_cast<const float*>(s_grad);
    for (int L = w; L < nvalid; L += SA_THREADS / 32) {
        unsigned long long mlo = s_mask[2 * L];
        unsigned long long mhi = s_mask[2 * L + 1];
        if ((mlo | mhi) == 0ull) continue;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        while (mlo) {
            const int j = __ffsll(static_cast<long long>(mlo)) - 1;
            mlo &= mlo - 1ull;
            const float* r = gs + j * SA_DIM + lane;
            a0 += r[0]; a1 += r[32]; a2 += r[64]; a3 += r[96];
        }
        while (mhi) {
            const int j = 64 + __ffsll(static_cast<long long>(mhi)) - 1;
            mhi &= mhi - 1ull;
            const float* r = gs + j * SA_DIM + lane;
            a0 += r[0]; a1 += r[32]; a2 += r[64]; a3 += r[96];
        }
        float* dst = table + static_cast<std::size_t>(s_key[L]) * SA_DIM + lane;
        atomicAdd(dst, a0);
        atomicAdd(dst + 32, a1);
        atomicAdd(dst + 64, a2);
        atomicAdd(dst + 96, a3);
    }
}

inline void launch_scatter_add(const float* grad, const int* index, float* table, long long n, int num_rows,
                               cudaStream_t stream) {
    const std::size_t tbytes = static_cast<std::size_t>(num_rows) * SA_DIM * sizeof(float);
    if (num_rows <= 0) return;
    if (n <= 0) {
        cudaMemsetAsync(table, 0, tbytes, stream);
        return;
    }
    if (n > SA_MAXN || num_rows > SA_MAXROWS) {
        cudaMemsetAsync(table, 0, tbytes, stream);
        const long long tot = n * SA_DIM;
        sa_fallback_kernel<<<(unsigned)((tot + 255) / 256), 256, 0, stream>>>(grad, index, table, n);
        return;
    }
    const bool vec = (reinterpret_cast<std::uintptr_t>(index) & 15u) == 0u;
    int *cnt = nullptr, *off = nullptr, *bsum = nullptr, *list = nullptr, *hi = nullptr, *hr = nullptr, *hcount = nullptr;
    cudaGetSymbolAddress(reinterpret_cast<void**>(&cnt), g_cnt);
    cudaGetSymbolAddress(reinterpret_cast<void**>(&off), g_off);
    cudaGetSymbolAddress(reinterpret_cast<void**>(&bsum), g_bsum);
    cudaGetSymbolAddress(reinterpret_cast<void**>(&list), g_list);
    cudaGetSymbolAddress(reinterpret_cast<void**>(&hi), g_hi);
    cudaGetSymbolAddress(reinterpret_cast<void**>(&hr), g_hr);
    cudaGetSymbolAddress(reinterpret_cast<void**>(&hcount), g_hcount);

    cudaMemsetAsync(cnt, 0, static_cast<std::size_t>(num_rows) * sizeof(int), stream);
    cudaMemsetAsync(hcount, 0, sizeof(int), stream);
    if (vec) sa_count_kernel<true><<<2048, 256, 0, stream>>>(index, cnt, n);
    else     sa_count_kernel<false><<<2048, 256, 0, stream>>>(index, cnt, n);
    const int nblk = (num_rows + SA_SCAN_CHUNK - 1) / SA_SCAN_CHUNK;
    sa_scan1_kernel<<<nblk, SA_SCAN_T, 0, stream>>>(cnt, off, bsum, num_rows);
    sa_scan3_kernel<<<nblk, SA_SCAN_T, 0, stream>>>(off, bsum, num_rows);
    sa_fill_kernel<<<(unsigned)((n + 2047) / 2048), 512, 0, stream>>>(index, cnt, off, list, hi, hr, hcount, n, vec);
    const unsigned long long lthreads = static_cast<unsigned long long>(num_rows) * 32ull;
    sa_light_kernel<<<(unsigned)((lthreads + 255) / 256), 256, 0, stream>>>(grad, list, cnt, off, table, num_rows);
    cudaFuncSetAttribute(scatter_add_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(SA_SMEM_BYTES));
    scatter_add_kernel<<<(unsigned)((n + SA_HT - 1) / SA_HT), SA_THREADS, SA_SMEM_BYTES, stream>>>(
        grad, hi, hr, hcount, table);
}
