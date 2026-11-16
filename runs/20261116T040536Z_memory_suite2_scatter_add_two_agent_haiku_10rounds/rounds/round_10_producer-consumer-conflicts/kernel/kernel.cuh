#pragma once
#include <cuda_runtime.h>
#include <cstddef>

constexpr int SA_DIM = 128;
constexpr int SA_CH = 32;
constexpr int SA_MAXN = 4194304;
constexpr int SA_MAXROWS = 4194304;
// Heavy path: 64-row tiles, 3 cp.async grad stages, persistent blocks.
constexpr int SA_TR = 64;
constexpr int SA_STG = 3;
constexpr int SA_PD = SA_STG - 1;
constexpr int SA_THREADS = 256;
constexpr size_t SA_SMEM_BYTES = (size_t)SA_STG * SA_TR * SA_DIM * sizeof(float) + (size_t)SA_STG * SA_TR * sizeof(int) + (size_t)SA_TR * sizeof(unsigned long long);
constexpr int SA_SCAN_T = 1024;
constexpr int SA_SCAN_CHUNK = 4096;

static __device__ int g_cnt[SA_MAXROWS];
static __device__ int g_off[SA_MAXROWS];
static __device__ int g_bsum[SA_MAXROWS / SA_SCAN_CHUNK];
static __device__ int g_list[SA_MAXN];
static __device__ int g_hi[SA_MAXN];
static __device__ int g_hr[SA_MAXN];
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

// Count entries per row (warp-aggregated so hot rows do one atomic per warp).
__global__ void sa_count_kernel(const int* __restrict__ index, int* __restrict__ cnt, long long n) {
    const int lane = threadIdx.x & 31;
    const long long nwarps = (long long)gridDim.x * (blockDim.x >> 5);
    const long long gw = (long long)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    for (long long b = gw * 32; b < n; b += nwarps * 32) {
        const long long i = b + lane;
        const bool v = i < n;
        const int key = v ? index[i] : -1;
        const unsigned m = __match_any_sync(0xffffffffu, key);
        if (v && lane == __ffs(m) - 1) atomicAdd(&cnt[key], __popc(m));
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

// Fill: light entries go into per-row CSR lists; heavy entries are compacted into a flat list.
__global__ void __launch_bounds__(512) sa_fill_kernel(const int* __restrict__ index, const int* __restrict__ cnt,
                                                      int* __restrict__ off, int* __restrict__ list,
                                                      int* __restrict__ hi, int* __restrict__ hr,
                                                      int* __restrict__ hcount, long long n) {
    __shared__ int wc[16];
    __shared__ int sbase;
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const long long i = (long long)blockIdx.x * 512 + tid;
    const bool v = i < n;
    const int key = v ? index[i] : 0;
    const bool heavy = v && (cnt[key] > SA_CH);
    if (v && !heavy) {
        const int pos = atomicAdd(&off[key], 1);
        list[pos] = (int)i;
    }
    const unsigned hb = __ballot_sync(0xffffffffu, heavy);
    const int wpre = __popc(hb & ((1u << lane) - 1u));
    if (lane == 0) wc[wid] = __popc(hb);
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        for (int w = 0; w < 16; ++w) tot += wc[w];
        sbase = (tot > 0) ? atomicAdd(hcount, tot) : 0;
    }
    __syncthreads();
    if (heavy) {
        int woff = 0;
        for (int w = 0; w < wid; ++w) woff += wc[w];
        const int pos = sbase + woff + wpre;
        hi[pos] = (int)i;
        hr[pos] = key;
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

__device__ __forceinline__ void sa_cp16(void* smem, const void* gmem) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem) : "memory");
}
__device__ __forceinline__ void sa_cp4(void* smem, const void* gmem) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s), "l"(gmem) : "memory");
}
__device__ __forceinline__ void sa_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void sa_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// Heavy entries only: persistent blocks, 64-row tiles, 3-stage cp.async pipeline,
// bitmask leader merge, one scalar atomicAdd per column per leader.
__global__ void __launch_bounds__(SA_THREADS, 1)
scatter_add_kernel(const float* __restrict__ grad, const int* __restrict__ hi, const int* __restrict__ hr,
                   const int* __restrict__ hcount, float* __restrict__ table) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* s_grad = reinterpret_cast<float*>(smem_raw);
    int* s_key = reinterpret_cast<int*>(smem_raw + SA_STG * SA_TR * SA_DIM * sizeof(float));
    unsigned long long* s_mask = reinterpret_cast<unsigned long long*>(
        smem_raw + SA_STG * SA_TR * SA_DIM * sizeof(float) + SA_STG * SA_TR * sizeof(int));

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    const int H = *hcount;
    const int ntiles = (H + SA_TR - 1) / SA_TR;
    if ((int)blockIdx.x >= ntiles) return;
    const int nk = (ntiles - 1 - (int)blockIdx.x) / (int)gridDim.x + 1;
    const float4* g4 = reinterpret_cast<const float4*>(grad);
    const int4* s_key4 = reinterpret_cast<const int4*>(s_key);

    auto tile_t0 = [&](int j) { return ((int)blockIdx.x + j * (int)gridDim.x) * SA_TR; };
    auto tile_nv = [&](int t0) { return (H - t0 < SA_TR) ? (H - t0) : SA_TR; };

    // Row indices for this thread's 8 grad rows (w + 8q) of tile j; -1 if invalid.
    auto load_idx = [&](int j, int (&g)[8]) {
        const int t0 = tile_t0(j);
        const int nv = (j < nk) ? tile_nv(t0) : 0;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int r = w + 8 * q;
            g[q] = (r < nv) ? hi[t0 + r] : -1;
        }
    };
    // Issue async copies of tile j into stage j % SA_STG.
    auto issue = [&](int j, const int (&g)[8]) {
        if (j >= nk) return;
        const int st = j % SA_STG;
        const int t0 = tile_t0(j);
        const int nv = tile_nv(t0);
        float* sg = s_grad + st * SA_TR * SA_DIM;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int r = w + 8 * q;
            if (g[q] >= 0) sa_cp16(sg + (r * 32 + lane) * 4, g4 + (size_t)g[q] * 32 + lane);
        }
        if (tid < SA_TR && tid < nv) sa_cp4(s_key + st * SA_TR + tid, hr + t0 + tid);
    };

    int ga[8], gb[8];
#pragma unroll
    for (int p = 0; p < SA_PD; ++p) {
        load_idx(p, ga);
        issue(p, ga);
        sa_commit();
    }
    load_idx(SA_PD, gb);

    for (int k = 0; k < nk; ++k) {
        sa_wait<SA_PD - 1>();
        __syncthreads();
#pragma unroll
        for (int q = 0; q < 8; ++q) ga[q] = gb[q];
        load_idx(k + SA_PD + 1, gb);
        issue(k + SA_PD, ga);
        sa_commit();

        const int st = k % SA_STG;
        const int t0 = tile_t0(k);
        const int nv = tile_nv(t0);
        if (tid < SA_TR) {
            unsigned long long lo = 0ull;
            if (tid < nv) {
                const int key = s_key[st * SA_TR + tid];
                const int4* kq = s_key4 + st * (SA_TR / 4);
#pragma unroll
                for (int c = 0; c < SA_TR / 4; ++c) {
                    const int4 q = kq[c];
                    const unsigned bits = (unsigned)(q.x == key) | ((unsigned)(q.y == key) << 1) |
                                          ((unsigned)(q.z == key) << 2) | ((unsigned)(q.w == key) << 3);
                    lo |= static_cast<unsigned long long>(bits) << (4 * c);
                }
                const unsigned long long valid = (nv >= 64) ? ~0ull : ((1ull << nv) - 1ull);
                lo &= valid;
            }
            const bool leader = (lo & ((1ull << tid) - 1ull)) == 0ull;
            s_mask[tid] = leader ? lo : 0ull;
        }
        __syncthreads();

        const float* gs = s_grad + st * SA_TR * SA_DIM;
        const int* sk = s_key + st * SA_TR;
        for (int L = w; L < nv; L += SA_THREADS / 32) {
            unsigned long long m = s_mask[L];
            if (m == 0ull) continue;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            while (m) {
                const int j = __ffsll(static_cast<long long>(m)) - 1;
                m &= m - 1ull;
                const float* r = gs + j * SA_DIM + lane;
                a0 += r[0]; a1 += r[32]; a2 += r[64]; a3 += r[96];
            }
            float* dst = table + static_cast<std::size_t>(sk[L]) * SA_DIM + lane;
            atomicAdd(dst, a0);
            atomicAdd(dst + 32, a1);
            atomicAdd(dst + 64, a2);
            atomicAdd(dst + 96, a3);
        }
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
    sa_count_kernel<<<2048, 256, 0, stream>>>(index, cnt, n);
    const int nblk = (num_rows + SA_SCAN_CHUNK - 1) / SA_SCAN_CHUNK;
    sa_scan1_kernel<<<nblk, SA_SCAN_T, 0, stream>>>(cnt, off, bsum, num_rows);
    sa_scan3_kernel<<<nblk, SA_SCAN_T, 0, stream>>>(off, bsum, num_rows);
    sa_fill_kernel<<<(unsigned)((n + 511) / 512), 512, 0, stream>>>(index, cnt, off, list, hi, hr, hcount, n);
    const unsigned long long lthreads = static_cast<unsigned long long>(num_rows) * 32ull;
    sa_light_kernel<<<(unsigned)((lthreads + 255) / 256), 256, 0, stream>>>(grad, list, cnt, off, table, num_rows);

    int sms = 0, dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    if (sms <= 0) sms = 142;
    cudaFuncSetAttribute(scatter_add_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(SA_SMEM_BYTES));
    const long long htiles = (n + SA_TR - 1) / SA_TR;
    const int grid = static_cast<int>(htiles < sms ? htiles : sms);
    scatter_add_kernel<<<grid, SA_THREADS, SA_SMEM_BYTES, stream>>>(grad, hi, hr, hcount, table);
}
