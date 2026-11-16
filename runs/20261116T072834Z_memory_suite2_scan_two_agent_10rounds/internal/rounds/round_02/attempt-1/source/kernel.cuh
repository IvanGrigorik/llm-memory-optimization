// Device-wide inclusive prefix sum (mod 2^32). Only this file is editable.
// Round 2: single-pass decoupled look-back scan (Merrill & Garland / CUB style).
//  * The separate tile-sum pass of round 1 is fused away: the input is read once and the
//    output is written once (2 GiB of DRAM traffic instead of round 1's 3 GiB).
//  * Cross-block ordering goes through one 64-bit status word per block (low 32 bits =
//    value, high 32 bits = flag: 0 invalid, 1 aggregate, 2 inclusive prefix). Warp 0 of
//    each block publishes its tile total, then probes 32 predecessors at a time with
//    volatile 64-bit loads, summing aggregates until it hits a block that has a prefix.
//    Value and flag share one aligned 64-bit word, so no fence ordering can be wrong, and
//    the result is deterministic for every n.
//  * Each thread issues its 4 uint4 loads back to back before using any of them, so the
//    load latency of the single streaming read is covered without shared-memory staging.
#pragma once
#include <cuda_runtime.h>

constexpr int SCAN_THREADS = 512;
constexpr int SCAN_ITEMS = 16;                        // 4 x uint4 per thread
constexpr int SCAN_TILE = SCAN_THREADS * SCAN_ITEMS;  // 8192 elements per block
constexpr int SCAN_WARPS = SCAN_THREADS / 32;
constexpr int VEC_WIDTH = 4;                          // uint32 per uint4
constexpr int SCAN_VECS = SCAN_ITEMS / VEC_WIDTH;     // 4 vector accesses per thread

constexpr unsigned int FLAG_AGGREGATE = 1u;
constexpr unsigned int FLAG_PREFIX = 2u;

__device__ __forceinline__ unsigned long long scan_pack(unsigned int value, unsigned int flag) {
    return (static_cast<unsigned long long>(flag) << 32) | static_cast<unsigned long long>(value);
}

// Main kernel: one tile per block, in-register scan, single coalesced read and write.
__global__ void __launch_bounds__(SCAN_THREADS)
scan_kernel(const unsigned int* __restrict__ in, unsigned int* __restrict__ out,
            unsigned long long* __restrict__ status, long long n) {
    __shared__ unsigned int s_warp_total[SCAN_WARPS];
    __shared__ unsigned int s_block_off;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const long long base = static_cast<long long>(blockIdx.x) * SCAN_TILE + static_cast<long long>(tid) * SCAN_ITEMS;
    const bool vec = ((reinterpret_cast<unsigned long long>(in) | reinterpret_cast<unsigned long long>(out)) & 15ull) == 0ull;
    const bool full = (base + SCAN_ITEMS <= n);

    // Four independent 16 B loads are issued before any of them is consumed.
    unsigned int v[SCAN_ITEMS];
    if (vec && full) {
        uint4 t[SCAN_VECS];
        #pragma unroll
        for (int k = 0; k < SCAN_VECS; ++k)
            t[k] = *reinterpret_cast<const uint4*>(in + base + k * VEC_WIDTH);
        #pragma unroll
        for (int k = 0; k < SCAN_VECS; ++k) {
            v[k * VEC_WIDTH + 0] = t[k].x;
            v[k * VEC_WIDTH + 1] = t[k].y;
            v[k * VEC_WIDTH + 2] = t[k].z;
            v[k * VEC_WIDTH + 3] = t[k].w;
        }
    } else {
        #pragma unroll
        for (int k = 0; k < SCAN_ITEMS; ++k)
            v[k] = (base + k < n) ? in[base + k] : 0u;
    }

    // Sequential scan inside the thread (wrapping unsigned arithmetic).
    #pragma unroll
    for (int k = 1; k < SCAN_ITEMS; ++k) v[k] += v[k - 1];
    const unsigned int thread_total = v[SCAN_ITEMS - 1];

    // Warp scan of the thread totals (shuffle only, no shared-memory tree).
    unsigned int inc = thread_total;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned int t = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += t;
    }
    const unsigned int warp_excl = inc - thread_total;
    if (lane == 31) s_warp_total[warp] = inc;
    __syncthreads();

    if (warp == 0) {
        const unsigned int x = (lane < SCAN_WARPS) ? s_warp_total[lane] : 0u;
        unsigned int s = x;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned int t = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += t;
        }
        if (lane < SCAN_WARPS) s_warp_total[lane] = s - x;  // per-warp exclusive offsets
        const unsigned int block_total = __shfl_sync(0xffffffffu, s, SCAN_WARPS - 1);

        volatile unsigned long long* st = reinterpret_cast<volatile unsigned long long*>(status);
        const unsigned int bid = blockIdx.x;
        if (bid == 0u) {
            if (lane == 0) { s_block_off = 0u; st[0] = scan_pack(block_total, FLAG_PREFIX); }
        } else {
            if (lane == 0) st[bid] = scan_pack(block_total, FLAG_AGGREGATE);
            unsigned int running = 0u;
            int idx = static_cast<int>(bid) - 1 - lane;
            for (;;) {
                unsigned int val = 0u, flag = FLAG_PREFIX;
                if (idx >= 0) {
                    unsigned long long w;
                    do { w = st[idx]; } while (static_cast<unsigned int>(w >> 32) == 0u);
                    val = static_cast<unsigned int>(w);
                    flag = static_cast<unsigned int>(w >> 32);
                }
                const unsigned int pfx = __ballot_sync(0xffffffffu, flag == FLAG_PREFIX);
                if (pfx != 0u) {
                    const int first = __ffs(static_cast<int>(pfx)) - 1;  // nearest prefix
                    running += __reduce_add_sync(0xffffffffu, (lane <= first) ? val : 0u);
                    break;
                }
                running += __reduce_add_sync(0xffffffffu, val);
                idx -= 32;
            }
            if (lane == 0) { s_block_off = running; st[bid] = scan_pack(running + block_total, FLAG_PREFIX); }
        }
    }
    __syncthreads();

    const unsigned int off = s_block_off + s_warp_total[warp] + warp_excl;

    if (vec && full) {
        #pragma unroll
        for (int k = 0; k < SCAN_VECS; ++k) {
            uint4 o4;
            o4.x = v[k * VEC_WIDTH + 0] + off;
            o4.y = v[k * VEC_WIDTH + 1] + off;
            o4.z = v[k * VEC_WIDTH + 2] + off;
            o4.w = v[k * VEC_WIDTH + 3] + off;
            *reinterpret_cast<uint4*>(out + base + k * VEC_WIDTH) = o4;
        }
    } else {
        #pragma unroll
        for (int k = 0; k < SCAN_ITEMS; ++k)
            if (base + k < n) out[base + k] = v[k] + off;
    }
}

// One pass over the data: tile scan, look-back for the block offset, single store.
inline void launch_scan(const unsigned int* in, unsigned int* out, long long n, cudaStream_t stream) {
    if (n <= 0) return;
    const long long blocks = (n + SCAN_TILE - 1) / SCAN_TILE;
    const size_t bytes = static_cast<size_t>(blocks) * sizeof(unsigned long long);
    unsigned long long* status = nullptr;
    if (cudaMallocAsync(reinterpret_cast<void**>(&status), bytes, stream) != cudaSuccess) return;
    // Status words must start at 0 (invalid) before any block looks back.
    if (cudaMemsetAsync(status, 0, bytes, stream) != cudaSuccess) {
        cudaFreeAsync(status, stream);
        return;
    }
    scan_kernel<<<static_cast<unsigned>(blocks), SCAN_THREADS, 0, stream>>>(in, out, status, n);
    cudaFreeAsync(status, stream);
}
