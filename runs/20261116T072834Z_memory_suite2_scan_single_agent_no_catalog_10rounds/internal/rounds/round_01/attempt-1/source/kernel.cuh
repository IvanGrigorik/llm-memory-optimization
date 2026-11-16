// Three-pass device scan: (1) per-tile reduce, (2) scan of tile totals, (3) tile scan + prefix add.
// Vectorized 16-byte (uint4) loads/stores and warp-shuffle block scans replace the shared-memory
// Blelloch tree, so there are no shared bank conflicts and only 3 __syncthreads per 2048 elements.
#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace sc {
constexpr int THREADS = 512;
constexpr int NWARPS = THREADS / 32;  // 16
constexpr int ITERS = 8;
}

__device__ __forceinline__ unsigned int warps_incl(unsigned int x, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        unsigned int y = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += y;
    }
    return x;
}

// (1) One block reduces one tile of THREADS*V*ITERS elements and stores the tile total.
template <int V>
__global__ __launch_bounds__(sc::THREADS) void reduce_kernel(const unsigned int* __restrict__ in,
                                                             unsigned int* __restrict__ sums,
                                                             long long n) {
    __shared__ unsigned int wsum[sc::NWARPS];
    const int t = threadIdx.x;
    const int w = t >> 5;
    const int lane = t & 31;
    const long long tile = (long long)sc::THREADS * V * sc::ITERS;
    const long long base = (long long)blockIdx.x * tile;
    unsigned int acc = 0u;
#pragma unroll
    for (int it = 0; it < sc::ITERS; ++it) {
        const long long idx = base + (long long)it * (sc::THREADS * V) + (long long)t * V;
        if (V == 4) {
            if (idx + 4 <= n) {
                const uint4 v = *reinterpret_cast<const uint4*>(in + idx);
                acc += v.x + v.y + v.z + v.w;
            } else {
                for (int j = 0; j < 4; ++j)
                    if (idx + j < n) acc += in[idx + j];
            }
        } else {
            if (idx < n) acc += in[idx];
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

// (2) Single block turns the tile totals into exclusive tile prefixes (in place).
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
        const unsigned int incl = warps_incl(v, lane);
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
        if (i < m) sums[i] = carry + wpref[w] + ex;
        carry += wpref[sc::NWARPS - 1] + wsum[sc::NWARPS - 1];
        __syncthreads();
    }
}

// (3) Local scan of one tile plus the exclusive prefix of all earlier tiles.
template <int V>
__global__ __launch_bounds__(sc::THREADS) void scan_kernel(const unsigned int* __restrict__ in,
                                                           unsigned int* __restrict__ out,
                                                           const unsigned int* __restrict__ tprefs,
                                                           long long n) {
    __shared__ unsigned int wsum[sc::NWARPS];
    __shared__ unsigned int wpref[sc::NWARPS];
    const int t = threadIdx.x;
    const int w = t >> 5;
    const int lane = t & 31;
    const long long tile = (long long)sc::THREADS * V * sc::ITERS;
    const long long base = (long long)blockIdx.x * tile;
    unsigned int carry = (blockIdx.x > 0) ? tprefs[blockIdx.x - 1] : 0u;
#pragma unroll
    for (int it = 0; it < sc::ITERS; ++it) {
        const long long idx = base + (long long)it * (sc::THREADS * V) + (long long)t * V;
        unsigned int v0 = 0u, v1 = 0u, v2 = 0u, v3 = 0u;
        if (V == 4) {
            if (idx + 4 <= n) {
                const uint4 v = *reinterpret_cast<const uint4*>(in + idx);
                v0 = v.x; v1 = v.y; v2 = v.z; v3 = v.w;
            } else {
                if (idx + 0 < n) v0 = in[idx + 0];
                if (idx + 1 < n) v1 = in[idx + 1];
                if (idx + 2 < n) v2 = in[idx + 2];
                if (idx + 3 < n) v3 = in[idx + 3];
            }
        } else {
            if (idx < n) v0 = in[idx];
        }
        const unsigned int p1 = v0 + v1;
        const unsigned int p2 = p1 + v2;
        const unsigned int p3 = p2 + v3;  // thread-local total
        const unsigned int incl = warps_incl(p3, lane);
        const unsigned int ex = incl - p3;  // sum of lower lanes in this warp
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
        if (V == 4) {
            if (idx + 4 <= n) {
                uint4 r;
                r.x = off + v0;
                r.y = off + p1;
                r.z = off + p2;
                r.w = off + p3;
                *reinterpret_cast<uint4*>(out + idx) = r;
            } else {
                if (idx + 0 < n) out[idx + 0] = off + v0;
                if (idx + 1 < n) out[idx + 1] = off + p1;
                if (idx + 2 < n) out[idx + 2] = off + p2;
                if (idx + 3 < n) out[idx + 3] = off + p3;
            }
        } else {
            if (idx < n) out[idx] = off + v0;
        }
        carry += wpref[sc::NWARPS - 1] + wsum[sc::NWARPS - 1];  // total of this 512*V chunk
        __syncthreads();
    }
}

inline void launch_scan(const unsigned int* in, unsigned int* out, long long n, cudaStream_t stream) {
    if (n <= 0) return;
    const int V = ((((uintptr_t)in | (uintptr_t)out) & 15u) == 0u) ? 4 : 1;
    const long long tile = (long long)sc::THREADS * V * sc::ITERS;
    long long blocks64 = (n + tile - 1) / tile;
    const unsigned int blocks = (unsigned int)blocks64;
    unsigned int* sums = nullptr;
    cudaMallocAsync(reinterpret_cast<void**>(&sums), (size_t)blocks * sizeof(unsigned int), stream);
    if (V == 4) {
        reduce_kernel<4><<<blocks, sc::THREADS, 0, stream>>>(in, sums, n);
        scan_sums_kernel<<<1, sc::THREADS, 0, stream>>>(sums, (int)blocks);
        scan_kernel<4><<<blocks, sc::THREADS, 0, stream>>>(in, out, sums, n);
    } else {
        reduce_kernel<1><<<blocks, sc::THREADS, 0, stream>>>(in, sums, n);
        scan_sums_kernel<<<1, sc::THREADS, 0, stream>>>(sums, (int)blocks);
        scan_kernel<1><<<blocks, sc::THREADS, 0, stream>>>(in, out, sums, n);
    }
    cudaFreeAsync(sums, stream);
}
