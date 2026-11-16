// Single-pass device scan in one persistent kernel (L2-tiled, device-wide barrier).
// Per segment (SEG = gridDim.x * CH = 426 * 16384 elements ~ 28 MB, sized so the whole read set
// stays resident in the 100 MB L2): (A) each block reduces its CH-element chunk and publishes the
// total, one device-wide barrier, (B) each block re-reads its chunk (L2 hit), scans it locally and
// writes it with the exclusive chunk prefix. DRAM traffic is the minimum 1 read + 1 write (2.1 GB),
// running at the measured DRAM wall (~820 GB/s, ~90% of peak sustained).
// This round: the phase-B block scan keeps the spill-free "table in shared memory" shape but
// double-buffers the warp prefix table by iteration parity, so the trailing syncthreads is gone
// (2 instead of 3 per iteration), and warp 0 builds the prefixes with a shuffle scan instead of
// thread 0's 16-step serial loop, publishing the chunk total as well. Each thread now performs
// two shared reads per iteration.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace p {
constexpr int THREADS = 512;
constexpr int NWARPS = THREADS / 32;      // 16
constexpr int PIT = THREADS * 4;          // elements per iteration (uint4 per thread)
constexpr int CH = 16384;                 // elements per block per segment
constexpr int ITERS = CH / PIT;           // 8
constexpr int MAXB = 4096;                // upper bound on resident blocks
}

__device__ int g_bar_count;               // barrier arrivals (zero-initialized)
__device__ int g_bar_gen;                 // barrier generation
__device__ unsigned int g_sums[2][p::MAXB];  // chunk totals, double buffered

__device__ __forceinline__ unsigned int warp_incl_scan(unsigned int x, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const unsigned int y = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += y;
    }
    return x;
}

// Device-wide barrier; safe because the grid is exactly the resident capacity.
__device__ __forceinline__ void grid_barrier() {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const int g = *((volatile int*)&g_bar_gen);
        if (atomicAdd(&g_bar_count, 1) == (int)gridDim.x - 1) {
            *((volatile int*)&g_bar_count) = 0;
            __threadfence();
            *((volatile int*)&g_bar_gen) = g + 1;
        } else {
            while (*((volatile int*)&g_bar_gen) == g) __nanosleep(64);
        }
    }
    __syncthreads();
}

__global__ __launch_bounds__(p::THREADS, 3) void scan_kernel(const unsigned int* __restrict__ in,
                                                             unsigned int* __restrict__ out,
                                                             long long n) {
    __shared__ unsigned int wsum[2][p::NWARPS];   // warp totals, parity buffered
    __shared__ unsigned int wpref[2][p::NWARPS];  // exclusive warp prefixes, parity buffered
    __shared__ unsigned int sh_itot[2];           // per-iteration chunk total
    __shared__ unsigned int sh_pb[p::NWARPS];
    __shared__ unsigned int sh_pa[p::NWARPS];
    __shared__ unsigned int sh_pref;
    __shared__ unsigned int sh_tot;
    const int t = threadIdx.x;
    const int w = t >> 5;
    const int lane = t & 31;
    const int b = blockIdx.x;
    const int nb = gridDim.x;
    const long long SEG = (long long)nb * p::CH;
    const long long nsegs = (n + SEG - 1) / SEG;
    unsigned int seg_base = 0u;

    for (long long k = 0; k < nsegs; ++k) {
        unsigned int* gs = g_sums[k & 1];  // double buffered: no barrier needed at the segment end
        const long long sbase = k * SEG + (long long)b * p::CH;

        // ---- phase A: total of this block's chunk of the segment
        unsigned int acc = 0u;
#pragma unroll
        for (int it = 0; it < p::ITERS; ++it) {
            const long long idx = sbase + (long long)it * p::PIT + (long long)t * 4;
            if (idx + 4 <= n) {
                const uint4 v = *reinterpret_cast<const uint4*>(in + idx);
                acc += v.x + v.y + v.z + v.w;
            } else if (idx < n) {
                for (int j = 0; j < 4; ++j)
                    if (idx + j < n) acc += in[idx + j];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) wsum[0][w] = acc;
        __syncthreads();
        if (t == 0) {
            unsigned int s = 0u;
#pragma unroll
            for (int i = 0; i < p::NWARPS; ++i) s += wsum[0][i];
            gs[b] = s;
        }

        grid_barrier();

        // ---- exclusive prefix of the chunk totals: this block's own, and the whole segment
        unsigned int pb = 0u, pa = 0u;
        for (int j = t; j < nb; j += p::THREADS) {
            const unsigned int v = gs[j];
            pa += v;
            if (j < b) pb += v;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            pb += __shfl_down_sync(0xffffffffu, pb, off);
            pa += __shfl_down_sync(0xffffffffu, pa, off);
        }
        if (lane == 0) { sh_pb[w] = pb; sh_pa[w] = pa; }
        __syncthreads();
        if (t == 0) {
            unsigned int s1 = 0u, s2 = 0u;
#pragma unroll
            for (int i = 0; i < p::NWARPS; ++i) { s1 += sh_pb[i]; s2 += sh_pa[i]; }
            sh_pref = seg_base + s1;
            sh_tot = s2;
        }
        __syncthreads();
        unsigned int carry = sh_pref;
        const unsigned int seg_tot = sh_tot;

        // ---- phase B: local scan of the chunk (re-read hits L2) plus the chunk prefix
#pragma unroll
        for (int it = 0; it < p::ITERS; ++it) {
            const int pp = it & 1;
            const long long idx = sbase + (long long)it * p::PIT + (long long)t * 4;
            unsigned int v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u;
            if (idx + 4 <= n) {
                const uint4 v = *reinterpret_cast<const uint4*>(in + idx);
                v0 = v.x; v1 = v.y; v2 = v.z; v3 = v.w;
            } else if (idx < n) {
                if (idx + 0 < n) v0 = in[idx + 0];
                if (idx + 1 < n) v1 = in[idx + 1];
                if (idx + 2 < n) v2 = in[idx + 2];
                if (idx + 3 < n) v3 = in[idx + 3];
            }
            const unsigned int p1 = v0 + v1;
            const unsigned int p2 = p1 + v2;
            const unsigned int p3 = p2 + v3;
            const unsigned int incl = warp_incl_scan(p3, lane);
            const unsigned int ex = incl - p3;
            if (lane == 31) wsum[pp][w] = incl;
            __syncthreads();
            if (w == 0) {  // warp 0 scans the 16 warp totals and publishes the chunk total
                const unsigned int v = (lane < p::NWARPS) ? wsum[pp][lane] : 0u;
                const unsigned int inc2 = warp_incl_scan(v, lane);
                if (lane < p::NWARPS) wpref[pp][lane] = inc2 - v;
                if (lane == p::NWARPS - 1) sh_itot[pp] = inc2;
            }
            __syncthreads();
            const unsigned int off = carry + wpref[pp][w] + ex;
            if (idx + 4 <= n) {
                uint4 r;
                r.x = off + v0;
                r.y = off + p1;
                r.z = off + p2;
                r.w = off + p3;
                *reinterpret_cast<uint4*>(out + idx) = r;
            } else if (idx < n) {
                if (idx + 0 < n) out[idx + 0] = off + v0;
                if (idx + 1 < n) out[idx + 1] = off + p1;
                if (idx + 2 < n) out[idx + 2] = off + p2;
                if (idx + 3 < n) out[idx + 3] = off + p3;
            }
            carry += sh_itot[pp];
        }
        seg_base += seg_tot;
    }
}

// ------------------------------------- scalar fallback (unaligned pointers only): 3-pass scan
namespace fb {
constexpr int THREADS = 512;
constexpr int NWARPS = THREADS / 32;
constexpr int ITERS = 8;
constexpr int TILE = THREADS * ITERS;  // 4096
}

__global__ __launch_bounds__(fb::THREADS) void reduce_kernel_s(const unsigned int* __restrict__ in,
                                                              unsigned int* __restrict__ sums,
                                                              long long n) {
    __shared__ unsigned int wsum[fb::NWARPS];
    const int t = threadIdx.x;
    const int w = t >> 5;
    const int lane = t & 31;
    const long long base = (long long)blockIdx.x * fb::TILE;
    unsigned int acc = 0u;
#pragma unroll
    for (int it = 0; it < fb::ITERS; ++it) {
        const long long idx = base + (long long)it * fb::THREADS + t;
        if (idx < n) acc += in[idx];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) wsum[w] = acc;
    __syncthreads();
    if (t == 0) {
        unsigned int s = 0u;
#pragma unroll
        for (int i = 0; i < fb::NWARPS; ++i) s += wsum[i];
        sums[blockIdx.x] = s;
    }
}

__global__ __launch_bounds__(fb::THREADS) void scan_sums_kernel(unsigned int* __restrict__ sums, int m) {
    __shared__ unsigned int wsum[fb::NWARPS];
    __shared__ unsigned int wpref[fb::NWARPS];
    const int t = threadIdx.x;
    const int w = t >> 5;
    const int lane = t & 31;
    unsigned int carry = 0u;
    for (int b = 0; b < m; b += fb::THREADS) {
        const int i = b + t;
        const unsigned int v = (i < m) ? sums[i] : 0u;
        const unsigned int incl = warp_incl_scan(v, lane);
        const unsigned int ex = incl - v;
        if (lane == 31) wsum[w] = incl;
        __syncthreads();
        if (t == 0) {
            unsigned int s = 0u;
#pragma unroll
            for (int q = 0; q < fb::NWARPS; ++q) {
                const unsigned int tmp = wsum[q];
                wpref[q] = s;
                s += tmp;
            }
        }
        __syncthreads();
        if (i < m) sums[i] = carry + wpref[w] + ex;
        carry += wpref[fb::NWARPS - 1] + wsum[fb::NWARPS - 1];
        __syncthreads();
    }
}

__global__ __launch_bounds__(fb::THREADS) void scan_kernel_s(const unsigned int* __restrict__ in,
                                                             unsigned int* __restrict__ out,
                                                             const unsigned int* __restrict__ tprefs,
                                                             long long n) {
    __shared__ unsigned int wsum[fb::NWARPS];
    __shared__ unsigned int wpref[fb::NWARPS];
    const int t = threadIdx.x;
    const int w = t >> 5;
    const int lane = t & 31;
    const long long base = (long long)blockIdx.x * fb::TILE;
    unsigned int carry = tprefs[blockIdx.x];
#pragma unroll
    for (int it = 0; it < fb::ITERS; ++it) {
        const long long idx = base + (long long)it * fb::THREADS + t;
        const unsigned int v = (idx < n) ? in[idx] : 0u;
        const unsigned int incl = warp_incl_scan(v, lane);
        const unsigned int ex = incl - v;
        if (lane == 31) wsum[w] = incl;
        __syncthreads();
        if (t == 0) {
            unsigned int s = 0u;
#pragma unroll
            for (int q = 0; q < fb::NWARPS; ++q) {
                const unsigned int tmp = wsum[q];
                wpref[q] = s;
                s += tmp;
            }
        }
        __syncthreads();
        const unsigned int off = carry + wpref[w] + ex;
        if (idx < n) out[idx] = off + v;
        carry += wpref[fb::NWARPS - 1] + wsum[fb::NWARPS - 1];
        __syncthreads();
    }
}

inline void launch_scan(const unsigned int* in, unsigned int* out, long long n, cudaStream_t stream) {
    if (n <= 0) return;

    if ((((uintptr_t)in | (uintptr_t)out) & 15u) != 0u) {  // unaligned: scalar 3-pass fallback
        const unsigned int blocks = (unsigned int)((n + fb::TILE - 1) / fb::TILE);
        unsigned int* sums = nullptr;
        if (cudaMallocAsync(reinterpret_cast<void**>(&sums), (size_t)blocks * sizeof(unsigned int), stream) != cudaSuccess) {
            cudaGetLastError();
            return;
        }
        reduce_kernel_s<<<blocks, fb::THREADS, 0, stream>>>(in, sums, n);
        scan_sums_kernel<<<1, fb::THREADS, 0, stream>>>(sums, (int)blocks);
        scan_kernel_s<<<blocks, fb::THREADS, 0, stream>>>(in, out, sums, n);
        cudaFreeAsync(sums, stream);
        return;
    }

    static long long cached_nb = 0;  // resident block count, queried once
    if (cached_nb == 0) {
        int dev = 0, sm = 0, bps = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, (const void*)scan_kernel, p::THREADS, 0);
        if (bps < 1) bps = 1;
        if (sm < 1) sm = 1;
        long long nb = (long long)sm * bps;
        if (nb > p::MAXB) nb = p::MAXB;
        if (nb < 1) nb = 1;
        cached_nb = nb;
    }
    long long nb = cached_nb;
    const long long need = (n + p::CH - 1) / p::CH;
    if (need < nb) nb = need;
    if (nb < 1) nb = 1;

    scan_kernel<<<(unsigned int)nb, p::THREADS, 0, stream>>>(in, out, n);
}
