// Three-pass device scan:
//   (1) reduce_kernel : per-tile total (tile = 512 threads x 4 uints x 8 iters = 16384 elements)
//   (2) scan_sums_kernel : in-place scan of the tile totals into EXCLUSIVE tile prefixes
//   (3) scan_kernel : local warp-shuffle scan of the tile + add of tprefs[blockIdx.x]
// All global traffic is 16-byte uint4; the block scan uses warp shuffles instead of a shared-memory
// Blelloch tree, so there are no shared bank conflicts and only 3 __syncthreads per 2048 elements.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace sc {
constexpr int THREADS = 512;
constexpr int NWARPS = THREADS / 32;  // 16
constexpr int ITERS = 8;
constexpr int VEC = 4;
constexpr int TILE = THREADS * VEC * ITERS;  // 16384 (vectorized path)
constexpr int TILE_S = THREADS * ITERS;      // 4096  (scalar fallback path)
}

__device__ __forceinline__ unsigned int warp_incl_scan(unsigned int x, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const unsigned int y = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += y;
    }
    return x;
}

// ---------------------------------------------------------------- pass 1: tile totals
__global__ __launch_bounds__(sc::THREADS) void reduce_kernel(const unsigned int* __restrict__ in,
                                                             unsigned int* __restrict__ sums,
                                                             long long n) {
    __shared__ unsigned int wsum[sc::NWARPS];
    const int t = threadIdx.x;
    const int w = t >> 5;
    const int lane = t & 31;
    const long long base = (long long)blockIdx.x * sc::TILE;
    unsigned int acc = 0u;
#pragma unroll
    for (int it = 0; it < sc::ITERS; ++it) {
        const long long idx = base + (long long)it * (sc::THREADS * sc::VEC) + (long long)t * sc::VEC;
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
    if (lane == 0) wsum[w] = acc;
    __syncthreads();
    if (t == 0) {
        unsigned int s = 0u;
#pragma unroll
        for (int i = 0; i < sc::NWARPS; ++i) s += wsum[i];
        sums[blockIdx.x] = s;
    }
}

// ------------------------------------------------- pass 2: scan tile totals (exclusive)
__global__ __launch_bounds__(sc::THREADS) void scan_sums_kernel(unsigned int* __restrict__ sums, int m) {
    __shared__ unsigned int wsum[sc::NWARPS];
    __shared__ unsigned int wpref[sc::NWARPS];
    const int t = threadIdx.x;
    const int w = t >> 5;
    const int lane = t & 31;
    unsigned int carry = 0u;
    for (int b = 0; b < m; b += sc::THREADS) {
        const int i = b + t;
        const unsigned int v = (i < m) ? sums[i] : 0u;
        const unsigned int incl = warp_incl_scan(v, lane);
        const unsigned int ex = incl - v;
        if (lane == 31) wsum[w] = incl;
        __syncthreads();
        if (t == 0) {
            unsigned int s = 0u;
#pragma unroll
            for (int k = 0; k < sc::NWARPS; ++k) {
                const unsigned int tmp = wsum[k];
                wpref[k] = s;
                s += tmp;
            }
        }
        __syncthreads();
        if (i < m) sums[i] = carry + wpref[w] + ex;  // exclusive prefix of the tile totals
        carry += wpref[sc::NWARPS - 1] + wsum[sc::NWARPS - 1];
        __syncthreads();
    }
}

// --------------------------------------- pass 3: tile scan + add exclusive tile prefix
__global__ __launch_bounds__(sc::THREADS) void scan_kernel(const unsigned int* __restrict__ in,
                                                           unsigned int* __restrict__ out,
                                                           const unsigned int* __restrict__ tprefs,
                                                           long long n) {
    __shared__ unsigned int wsum[sc::NWARPS];
    __shared__ unsigned int wpref[sc::NWARPS];
    const int t = threadIdx.x;
    const int w = t >> 5;
    const int lane = t & 31;
    const long long base = (long long)blockIdx.x * sc::TILE;
    unsigned int carry = tprefs[blockIdx.x];  // sum of all earlier tiles
#pragma unroll
    for (int it = 0; it < sc::ITERS; ++it) {
        const long long idx = base + (long long)it * (sc::THREADS * sc::VEC) + (long long)t * sc::VEC;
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
        const unsigned int p3 = p2 + v3;  // thread-local total
        const unsigned int incl = warp_incl_scan(p3, lane);
        const unsigned int ex = incl - p3;  // sum of the lower lanes of this warp
        if (lane == 31) wsum[w] = incl;
        __syncthreads();
        if (t == 0) {
            unsigned int s = 0u;
#pragma unroll
            for (int k = 0; k < sc::NWARPS; ++k) {
                const unsigned int tmp = wsum[k];
                wpref[k] = s;
                s += tmp;
            }
        }
        __syncthreads();
        const unsigned int off = carry + wpref[w] + ex;  // sum of everything before this group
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
        carry += wpref[sc::NWARPS - 1] + wsum[sc::NWARPS - 1];  // total of this 2048-element chunk
        __syncthreads();
    }
}

// ------------------------------------- scalar fallbacks (only for unaligned pointers)
__global__ __launch_bounds__(sc::THREADS) void reduce_kernel_s(const unsigned int* __restrict__ in,
                                                              unsigned int* __restrict__ sums,
                                                              long long n) {
    __shared__ unsigned int wsum[sc::NWARPS];
    const int t = threadIdx.x;
    const int w = t >> 5;
    const int lane = t & 31;
    const long long base = (long long)blockIdx.x * sc::TILE_S;
    unsigned int acc = 0u;
#pragma unroll
    for (int it = 0; it < sc::ITERS; ++it) {
        const long long idx = base + (long long)it * sc::THREADS + t;
        if (idx < n) acc += in[idx];
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    if (lane == 0) wsum[w] = acc;
    __syncthreads();
    if (t == 0) {
        unsigned int s = 0u;
#pragma unroll
        for (int i = 0; i < sc::NWARPS; ++i) s += wsum[i];
        sums[blockIdx.x] = s;
    }
}

__global__ __launch_bounds__(sc::THREADS) void scan_kernel_s(const unsigned int* __restrict__ in,
                                                             unsigned int* __restrict__ out,
                                                             const unsigned int* __restrict__ tprefs,
                                                             long long n) {
    __shared__ unsigned int wsum[sc::NWARPS];
    __shared__ unsigned int wpref[sc::NWARPS];
    const int t = threadIdx.x;
    const int w = t >> 5;
    const int lane = t & 31;
    const long long base = (long long)blockIdx.x * sc::TILE_S;
    unsigned int carry = tprefs[blockIdx.x];
#pragma unroll
    for (int it = 0; it < sc::ITERS; ++it) {
        const long long idx = base + (long long)it * sc::THREADS + t;
        const unsigned int v = (idx < n) ? in[idx] : 0u;
        const unsigned int incl = warp_incl_scan(v, lane);
        const unsigned int ex = incl - v;
        if (lane == 31) wsum[w] = incl;
        __syncthreads();
        if (t == 0) {
            unsigned int s = 0u;
#pragma unroll
            for (int k = 0; k < sc::NWARPS; ++k) {
                const unsigned int tmp = wsum[k];
                wpref[k] = s;
                s += tmp;
            }
        }
        __syncthreads();
        const unsigned int off = carry + wpref[w] + ex;
        if (idx < n) out[idx] = off + v;
        carry += wpref[sc::NWARPS - 1] + wsum[sc::NWARPS - 1];
        __syncthreads();
    }
}

inline void launch_scan(const unsigned int* in, unsigned int* out, long long n, cudaStream_t stream) {
    if (n <= 0) return;
    const bool vec = ((((uintptr_t)in | (uintptr_t)out) & 15u) == 0u);
    const long long tile = vec ? (long long)sc::TILE : (long long)sc::TILE_S;
    const unsigned int blocks = (unsigned int)((n + tile - 1) / tile);
    unsigned int* sums = nullptr;
    if (cudaMallocAsync(reinterpret_cast<void**>(&sums), (size_t)blocks * sizeof(unsigned int), stream) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    if (vec) {
        reduce_kernel<<<blocks, sc::THREADS, 0, stream>>>(in, sums, n);
        scan_sums_kernel<<<1, sc::THREADS, 0, stream>>>(sums, (int)blocks);
        scan_kernel<<<blocks, sc::THREADS, 0, stream>>>(in, out, sums, n);
    } else {
        reduce_kernel_s<<<blocks, sc::THREADS, 0, stream>>>(in, sums, n);
        scan_sums_kernel<<<1, sc::THREADS, 0, stream>>>(sums, (int)blocks);
        scan_kernel_s<<<blocks, sc::THREADS, 0, stream>>>(in, out, sums, n);
    }
    cudaFreeAsync(sums, stream);
}
