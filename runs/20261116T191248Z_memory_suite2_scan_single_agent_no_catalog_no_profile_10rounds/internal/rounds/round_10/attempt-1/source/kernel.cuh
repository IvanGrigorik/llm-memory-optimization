// Single-pass device-wide inclusive scan with decoupled look-back.
// Round 10: keeps round-7's winning order (offsets computed before the look-back) but
// publishes the tile aggregate immediately after the warp-total barrier, so successors
// observe aggregates sooner and spend less time spinning on L2. Block prefix is folded
// into the same add pass (pex[r] += ex in place, then v[r] += pex[r] + bp).
#pragma once
#include <cuda_runtime.h>

constexpr int BLOCK_THREADS = 512;
constexpr int ROWS = 8;                        // uint4 groups per thread
constexpr int ROW_ELEMS = BLOCK_THREADS * 4;
constexpr int TILE = ROWS * ROW_ELEMS;         // 16384 elements per block
constexpr int NWARPS = BLOCK_THREADS / 32;
constexpr int NT = ROWS * NWARPS;
constexpr int PER = NT / 32;
constexpr int MAX_STATIC_TILES = 1 << 19;

constexpr unsigned int FLAG_AGGREGATE = 1u;
constexpr unsigned int FLAG_PREFIX = 2u;

static __device__ unsigned long long g_scan_status[MAX_STATIC_TILES];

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
                            unsigned int epoch,
                            long long n) {
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const long long base = (long long)blockIdx.x * TILE;
    const bool full = (base + (long long)TILE) <= n;

    __shared__ unsigned int warpFlat[NT];
    __shared__ unsigned int s_block_prefix;

    uint4 v[ROWS];
    if (full) {
        const uint4* src = reinterpret_cast<const uint4*>(in + base);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) v[r] = __ldcs(&src[r * BLOCK_THREADS + t]);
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

    // Per-thread scan inside each uint4, then warp scan of the 4-element group sums.
    unsigned int pex[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        v[r].y += v[r].x;
        v[r].z += v[r].y;
        v[r].w += v[r].z;
        const unsigned int g = v[r].w;
        const unsigned int p = warp_incl_scan(g, lane);
        pex[r] = p - g;
        if (lane == 31) warpFlat[r * NWARPS + warp] = p;
    }
    __syncthreads();

    // One warp turns the NT warp totals into inclusive prefixes in row-major order.
    if (t < 32) {
        unsigned int vals[PER];
#pragma unroll
        for (int i = 0; i < PER; ++i) vals[i] = warpFlat[lane * PER + i];
#pragma unroll
        for (int i = 1; i < PER; ++i) vals[i] += vals[i - 1];
        const unsigned int tot = vals[PER - 1];
        const unsigned int inc = warp_incl_scan(tot, lane);
        const unsigned int pre = inc - tot;
#pragma unroll
        for (int i = 0; i < PER; ++i) warpFlat[lane * PER + i] = vals[i] + pre;
    }
    __syncthreads();

    const unsigned int tag_agg = (epoch << 2) | FLAG_AGGREGATE;
    const unsigned int tag_pre = (epoch << 2) | FLAG_PREFIX;
    const unsigned int tile_total = warpFlat[NT - 1];

    // Publish this tile's aggregate (or block 0's prefix) as early as possible.
    if (t == 0) {
        if (blockIdx.x == 0)
            st_status(&status[0], ((unsigned long long)tag_pre << 32) | (unsigned long long)tile_total);
        else
            st_status(&status[blockIdx.x],
                      ((unsigned long long)tag_agg << 32) | (unsigned long long)tile_total);
    }

    // Tile-local offsets (block prefix added after the look-back).
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int id = r * NWARPS + warp;
        pex[r] += (id == 0) ? 0u : warpFlat[id - 1];
    }

    // Warp-parallel decoupled look-back for the block's exclusive prefix.
    unsigned int excl = 0u;
    if (blockIdx.x == 0) {
        if (t == 0) s_block_prefix = 0u;
    } else if (t < 32) {
        int pred = (int)blockIdx.x - 1;
        while (true) {
            const int idx = pred - lane;
            unsigned int flag, val;
            if (idx >= 0) {
                const unsigned long long s = ld_status(&status[idx]);
                const unsigned int hi = (unsigned int)(s >> 32);
                flag = ((hi >> 2) == epoch) ? (hi & 3u) : 0u;
                val  = (unsigned int)s;
            } else {
                flag = FLAG_PREFIX;
                val  = 0u;
            }
            const unsigned int prefix_mask = __ballot_sync(0xffffffffu, flag == FLAG_PREFIX);
            const unsigned int agg_mask    = __ballot_sync(0xffffffffu, flag == FLAG_AGGREGATE);
            const int k = __ffs((int)prefix_mask) - 1;
            const int nf = __ffs((int)(~agg_mask));
            const int m = (nf == 0) ? 32 : (nf - 1);
            if (k >= 0 && k <= m) {
                const unsigned int sc = warp_incl_scan(val, lane);
                excl += __shfl_sync(0xffffffffu, sc, k);
                break;
            } else if (m > 0) {
                const unsigned int sc = warp_incl_scan(val, lane);
                excl += __shfl_sync(0xffffffffu, sc, m - 1);
                pred -= m;
            }
        }
        if (lane == 0) {
            st_status(&status[blockIdx.x],
                      ((unsigned long long)tag_pre << 32) | (unsigned long long)(excl + tile_total));
            s_block_prefix = excl;
        }
    }
    __syncthreads();

    const unsigned int bp = s_block_prefix;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const unsigned int off = pex[r] + bp;
        v[r].x += off; v[r].y += off; v[r].z += off; v[r].w += off;
    }

    if (full) {
        uint4* dst = reinterpret_cast<uint4*>(out + base);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) __stwt(&dst[r * BLOCK_THREADS + t], v[r]);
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
    static unsigned int s_epoch = 0;
    static unsigned long long* s_static_ptr = nullptr;

    unsigned long long* status;
    unsigned int epoch;
    void* raw = nullptr;
    if (tiles <= (long long)MAX_STATIC_TILES) {
        if (s_static_ptr == nullptr) {
            void* p = nullptr;
            cudaGetSymbolAddress(&p, g_scan_status);
            s_static_ptr = static_cast<unsigned long long*>(p);
        }
        status = s_static_ptr;
        epoch = ++s_epoch;
        if (epoch >= (1u << 30)) { s_epoch = 1u; epoch = 1u; }
    } else {
        cudaMallocAsync(&raw, (size_t)tiles * sizeof(unsigned long long), stream);
        cudaMemsetAsync(raw, 0, (size_t)tiles * sizeof(unsigned long long), stream);
        status = static_cast<unsigned long long*>(raw);
        epoch = 0u;
    }
    scan_kernel<<<(unsigned int)tiles, BLOCK_THREADS, 0, stream>>>(in, out, status, epoch, n);
    if (raw != nullptr) cudaFreeAsync(raw, stream);
}
