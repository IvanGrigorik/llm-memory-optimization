// Single-pass decoupled look-back inclusive scan (uint32, wrapping).
// Each block takes a dynamic tile id, loads 4096 elements with streaming uint4 loads,
// stages them in shared memory, scans per-thread contiguous runs, and resolves its
// exclusive prefix via wide look-back over per-tile status words (flag<<32 | value).
// Occupancy is capped at 2 blocks/SM via launch bounds (concurrency was not the limiter).
#pragma once
#include <cuda_runtime.h>

constexpr int SCAN_THREADS = 256;
constexpr int SCAN_VPT = 4;                              // uint4 vectors per thread
constexpr int SCAN_ITEMS = SCAN_VPT * 4;                 // 16 elements per thread
constexpr int SCAN_TILE = SCAN_THREADS * SCAN_ITEMS;     // 4096 elements per tile
constexpr int SCAN_TILE_V = SCAN_THREADS * SCAN_VPT;     // uint4 per tile
constexpr int SCAN_WARPS = SCAN_THREADS / 32;
constexpr int LB_W = 4;                                  // look-back loads per lane per round

__device__ __forceinline__ unsigned long long status_load(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void status_store(unsigned long long* p, unsigned long long v) {
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ unsigned int warp_sum(unsigned int v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void __launch_bounds__(SCAN_THREADS, 2)
scan_kernel(const unsigned int* __restrict__ in, unsigned int* __restrict__ out,
            unsigned long long* __restrict__ status, unsigned int* __restrict__ counter, long long n) {
    __shared__ uint4 s4[SCAN_TILE_V];
    __shared__ unsigned int warp_sums[SCAN_WARPS];
    __shared__ unsigned int s_tile, s_excl;
    unsigned int* s = reinterpret_cast<unsigned int*>(s4);

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const unsigned int full = 0xffffffffu;

    // Dynamic tile assignment (in-order), so look-back predecessors are always resident.
    if (t == 0) s_tile = atomicAdd(counter, 1u);
    __syncthreads();
    const unsigned int tile = s_tile;
    const long long base = static_cast<long long>(tile) * SCAN_TILE;

    // Streaming coalesced load into shared memory (natural element order).
    if (base + SCAN_TILE <= n) {
        const uint4* in4 = reinterpret_cast<const uint4*>(in + base);
#pragma unroll
        for (int k = 0; k < SCAN_VPT; ++k) s4[k * SCAN_THREADS + t] = __ldcs(in4 + k * SCAN_THREADS + t);
    } else {
        for (int j = t; j < SCAN_TILE; j += SCAN_THREADS) {
            const long long idx = base + j;
            s[j] = idx < n ? in[idx] : 0u;
        }
    }
    __syncthreads();

    // Each thread reads its 16 contiguous elements and scans them locally.
    unsigned int r[SCAN_ITEMS];
#pragma unroll
    for (int q = 0; q < SCAN_VPT; ++q) {
        const uint4 x = s4[t * SCAN_VPT + q];
        r[4 * q + 0] = x.x; r[4 * q + 1] = x.y; r[4 * q + 2] = x.z; r[4 * q + 3] = x.w;
    }
#pragma unroll
    for (int j = 1; j < SCAN_ITEMS; ++j) r[j] += r[j - 1];
    const unsigned int sum = r[SCAN_ITEMS - 1];

    // Block-wide exclusive scan of thread sums: warp scan, then scan of warp totals.
    unsigned int x = sum;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned int y = __shfl_up_sync(full, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) warp_sums[warp] = x;
    __syncthreads();  // A

    if (warp == 0) {
        unsigned int w = (lane < SCAN_WARPS) ? warp_sums[lane] : 0u;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned int y = __shfl_up_sync(full, w, o);
            if (lane >= o) w += y;
        }
        if (lane < SCAN_WARPS) warp_sums[lane] = w;
        const unsigned int total = __shfl_sync(full, w, SCAN_WARPS - 1);
        if (lane == 0) {
            // Publish aggregate (tile 0 publishes its inclusive prefix directly).
            const unsigned long long packed = (static_cast<unsigned long long>(tile == 0 ? 2u : 1u) << 32) | total;
            status_store(&status[tile], packed);
        }
    }
    __syncthreads();  // B

    const unsigned int warp_off = warp ? warp_sums[warp - 1] : 0u;
    const unsigned int excl_t = (x - sum) + warp_off;

    // Warp 0 resolves the exclusive tile prefix by wide look-back over predecessors.
    if (warp == 0) {
        unsigned int excl = 0u;
        if (tile != 0) {
            const unsigned int total = warp_sums[SCAN_WARPS - 1];
            long long hi = static_cast<long long>(tile) - 1;
            bool found = false;
            while (!found) {
                unsigned long long st[LB_W];
#pragma unroll
                for (int w = 0; w < LB_W; ++w) {
                    const long long idx = hi - (w * 32 + lane);
                    st[w] = idx >= 0 ? status_load(&status[idx]) : (2ull << 32);
                }
#pragma unroll
                for (int w = 0; w < LB_W; ++w) {
                    const long long idx = hi - (w * 32 + lane);
                    if (idx >= 0) {
                        while ((st[w] >> 32) == 0ull) st[w] = status_load(&status[idx]);
                    }
                }
#pragma unroll
                for (int w = 0; w < LB_W; ++w) {
                    const unsigned int val = static_cast<unsigned int>(st[w]);
                    const bool isP = (st[w] >> 32) == 2ull;
                    const unsigned int pm = __ballot_sync(full, isP);
                    if (!found) {
                        if (pm) {
                            const int k = __ffs(pm) - 1;
                            const unsigned int c = (lane <= k) ? val : 0u;
                            excl += warp_sum(c);
                            found = true;
                        } else {
                            excl += warp_sum(val);
                        }
                    }
                }
                hi -= 32 * LB_W;
            }
            if (lane == 0) {
                const unsigned long long packed = (2ull << 32) | (excl + total);
                status_store(&status[tile], packed);
            }
        }
        if (lane == 0) s_excl = excl;
    }
    __syncthreads();  // C

    // Add global prefix; write results back into shared memory.
    const unsigned int prefix = s_excl + excl_t;
#pragma unroll
    for (int j = 0; j < SCAN_ITEMS; ++j) r[j] += prefix;
#pragma unroll
    for (int q = 0; q < SCAN_VPT; ++q)
        s4[t * SCAN_VPT + q] = make_uint4(r[4 * q + 0], r[4 * q + 1], r[4 * q + 2], r[4 * q + 3]);
    __syncthreads();  // D

    // Coalesced streaming store.
    if (base + SCAN_TILE <= n) {
        uint4* out4 = reinterpret_cast<uint4*>(out + base);
#pragma unroll
        for (int k = 0; k < SCAN_VPT; ++k) __stcs(out4 + k * SCAN_THREADS + t, s4[k * SCAN_THREADS + t]);
    } else {
        for (int j = t; j < SCAN_TILE; j += SCAN_THREADS) {
            const long long idx = base + j;
            if (idx < n) out[idx] = s[j];
        }
    }
}

inline void launch_scan(const unsigned int* in, unsigned int* out, long long n, cudaStream_t stream) {
    if (n <= 0) return;
    const long long tiles = (n + SCAN_TILE - 1) / SCAN_TILE;
    const size_t bytes = 8 + static_cast<size_t>(tiles) * sizeof(unsigned long long);
    void* buf = nullptr;
    cudaMallocAsync(&buf, bytes, stream);
    cudaMemsetAsync(buf, 0, bytes, stream);  // zero counter and status flags
    unsigned int* counter = static_cast<unsigned int*>(buf);
    unsigned long long* status = reinterpret_cast<unsigned long long*>(static_cast<char*>(buf) + 8);
    scan_kernel<<<static_cast<unsigned>(tiles), SCAN_THREADS, 0, stream>>>(in, out, status, counter, n);
    cudaFreeAsync(buf, stream);
}
