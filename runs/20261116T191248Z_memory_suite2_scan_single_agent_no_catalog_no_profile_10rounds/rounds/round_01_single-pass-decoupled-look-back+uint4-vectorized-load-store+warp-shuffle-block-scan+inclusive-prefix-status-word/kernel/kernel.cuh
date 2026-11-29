// Single-pass device-wide inclusive scan using decoupled look-back.
// Status word holds each tile's INCLUSIVE prefix (sum of tiles 0..tile), so a
// successor stopping at a PREFIX word gets exactly its own exclusive prefix.
#pragma once
#include <cuda_runtime.h>

constexpr int BLOCK_THREADS = 256;
constexpr int ROWS = 8;                        // uint4 groups per thread
constexpr int ROW_ELEMS = BLOCK_THREADS * 4;   // elements covered by one "row"
constexpr int TILE = ROWS * ROW_ELEMS;         // 8192 elements per block
constexpr int NWARPS = BLOCK_THREADS / 32;

constexpr unsigned int FLAG_AGGREGATE = 1u;
constexpr unsigned int FLAG_PREFIX = 2u;

__device__ __forceinline__ unsigned long long ld_status(const unsigned long long* p) {
    return *(volatile const unsigned long long*)p;
}
__device__ __forceinline__ void st_status(unsigned long long* p, unsigned long long v) {
    *(volatile unsigned long long*)p = v;
}
__device__ __forceinline__ unsigned int warp_incl_scan(unsigned int x, int lane) {
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        unsigned int y = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += y;
    }
    return x;
}

__global__ void scan_kernel(const unsigned int* __restrict__ in,
                            unsigned int* __restrict__ out,
                            unsigned long long* __restrict__ status,
                            long long n) {
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const long long base = (long long)blockIdx.x * TILE;
    const bool full = (base + (long long)TILE) <= n;

    __shared__ unsigned int warpW[ROWS][NWARPS];
    __shared__ unsigned int s_block_prefix;

    uint4 v[ROWS];
    if (full) {
        const uint4* src = reinterpret_cast<const uint4*>(in + base);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) v[r] = src[r * BLOCK_THREADS + t];
    } else {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const long long idx = base + (long long)r * ROW_ELEMS + 4 * t;
            unsigned int tmp[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) tmp[k] = (idx + k < n) ? in[idx + k] : 0u;
            v[r].x = tmp[0]; v[r].y = tmp[1]; v[r].z = tmp[2]; v[r].w = tmp[3];
        }
    }

    // Sequential scan inside each uint4, then warp scan of the 4-element group sums.
    unsigned int g[ROWS], p[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        v[r].y += v[r].x;
        v[r].z += v[r].y;
        v[r].w += v[r].z;
        g[r] = v[r].w;
        p[r] = warp_incl_scan(g[r], lane);
        if (lane == 31) warpW[r][warp] = p[r];
    }
    __syncthreads();

    // Row offsets and tile total from the per-warp totals.
    unsigned int rowOff[ROWS];
    unsigned int acc = 0;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        unsigned int s = 0;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) s += warpW[r][w];
        rowOff[r] = acc;
        acc += s;
    }
    const unsigned int tile_total = acc;

#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        unsigned int wp = 0;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) wp += (w < warp) ? warpW[r][w] : 0u;
        const unsigned int off = rowOff[r] + wp + (p[r] - g[r]);
        v[r].x += off; v[r].y += off; v[r].z += off; v[r].w += off;
    }

    // Publish aggregate as early as possible, then warp-parallel decoupled look-back.
    unsigned int excl = 0u;
    if (blockIdx.x == 0) {
        if (t == 0) {
            st_status(&status[0], ((unsigned long long)FLAG_PREFIX << 32) | (unsigned long long)tile_total);
            s_block_prefix = 0u;
        }
    } else {
        if (t == 0)
            st_status(&status[blockIdx.x],
                      ((unsigned long long)FLAG_AGGREGATE << 32) | (unsigned long long)tile_total);
        if (t < 32) {
            int pred = (int)blockIdx.x - 1;
            while (true) {
                const int idx = pred - lane;
                unsigned long long s = 0ull;
                if (idx >= 0) s = ld_status(&status[idx]);
                const unsigned int flag = (idx >= 0) ? (unsigned int)(s >> 32) : FLAG_PREFIX;
                const unsigned int val  = (idx >= 0) ? (unsigned int)s : 0u;
                const unsigned int prefix_mask = __ballot_sync(0xffffffffu, flag == FLAG_PREFIX);
                const unsigned int agg_mask    = __ballot_sync(0xffffffffu, flag == FLAG_AGGREGATE);
                const int k = __ffs((int)prefix_mask) - 1;    // first predecessor with inclusive prefix
                const int nf = __ffs((int)(~agg_mask));
                const int m = (nf == 0) ? 32 : (nf - 1);      // ready-aggregate run from lane 0
                if (k >= 0 && k <= m) {
                    const unsigned int sc = warp_incl_scan(val, lane);
                    excl += __shfl_sync(0xffffffffu, sc, k);
                    break;
                } else if (m > 0) {
                    const unsigned int sc = warp_incl_scan(val, lane);
                    excl += __shfl_sync(0xffffffffu, sc, m - 1);
                    pred -= m;
                } else {
                    __nanosleep(20);
                }
            }
            if (lane == 0) {
                st_status(&status[blockIdx.x],
                          ((unsigned long long)FLAG_PREFIX << 32) | (unsigned long long)(excl + tile_total));
                s_block_prefix = excl;
            }
        }
    }
    __syncthreads();

    const unsigned int bp = s_block_prefix;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        v[r].x += bp; v[r].y += bp; v[r].z += bp; v[r].w += bp;
    }

    if (full) {
        uint4* dst = reinterpret_cast<uint4*>(out + base);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) dst[r * BLOCK_THREADS + t] = v[r];
    } else {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const long long idx = base + (long long)r * ROW_ELEMS + 4 * t;
            if (idx + 0 < n) out[idx + 0] = v[r].x;
            if (idx + 1 < n) out[idx + 1] = v[r].y;
            if (idx + 2 < n) out[idx + 2] = v[r].z;
            if (idx + 3 < n) out[idx + 3] = v[r].w;
        }
    }
}

inline void launch_scan(const unsigned int* in, unsigned int* out, long long n, cudaStream_t stream) {
    if (n <= 0) return;
    const long long tiles = (n + TILE - 1) / TILE;
    const size_t bytes = (size_t)tiles * sizeof(unsigned long long);
    void* raw = nullptr;
    cudaMallocAsync(&raw, bytes, stream);
    unsigned long long* status = static_cast<unsigned long long*>(raw);
    cudaMemsetAsync(status, 0, bytes, stream);
    scan_kernel<<<(unsigned int)tiles, BLOCK_THREADS, 0, stream>>>(in, out, status, n);
    cudaFreeAsync(status, stream);
}
