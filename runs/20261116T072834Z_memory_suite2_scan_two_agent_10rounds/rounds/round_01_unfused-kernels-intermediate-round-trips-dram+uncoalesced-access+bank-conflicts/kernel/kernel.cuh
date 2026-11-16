// Device-wide inclusive prefix sum (mod 2^32). Only this file is editable.
// Round 1: deterministic reduce-then-scan instead of the recursive Blelloch passes.
//  * The baseline's separate add_tile_offsets pass re-read and re-wrote the whole 1 GiB output;
//    it is fused away: out is written exactly once (4 GiB -> 3 GiB of DRAM traffic).
//  * Every global access is a 16-byte uint4 transaction, thread-contiguous, so each warp
//    instruction covers 512 contiguous bytes (fully coalesced, no half-used sectors).
//  * The strided Blelloch tree in shared memory (bank conflicts, 10 barriers) is replaced by
//    warp-shuffle scans plus a linear per-warp array (conflict-free / broadcast only).
//  * No inter-block spin protocol, so the result is deterministic for every n.
#pragma once
#include <cuda_runtime.h>

constexpr int SCAN_THREADS = 512;
constexpr int SCAN_ITEMS = 4;                         // one uint4 per thread
constexpr int SCAN_TILE = SCAN_THREADS * SCAN_ITEMS;  // 2048 elements per tile
constexpr int SCAN_WARPS = SCAN_THREADS / 32;
constexpr int PART_THREADS = 1024;

// Pass 1: one total per tile (streaming read only, no output traffic).
__global__ void __launch_bounds__(SCAN_THREADS)
scan_tile_sums(const unsigned int* __restrict__ in, unsigned int* __restrict__ partials, long long n) {
    __shared__ unsigned int s_warp[SCAN_WARPS];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const long long base = static_cast<long long>(blockIdx.x) * SCAN_TILE + static_cast<long long>(tid) * SCAN_ITEMS;
    const bool vec = (reinterpret_cast<unsigned long long>(in) & 15ull) == 0ull;

    unsigned int sum;
    if (vec && base + SCAN_ITEMS <= n) {
        const uint4 t = *reinterpret_cast<const uint4*>(in + base);
        sum = t.x + t.y + t.z + t.w;
    } else if (base < n) {
        sum = ((base + 0 < n) ? in[base + 0] : 0u) + ((base + 1 < n) ? in[base + 1] : 0u)
            + ((base + 2 < n) ? in[base + 2] : 0u) + ((base + 3 < n) ? in[base + 3] : 0u);
    } else {
        sum = 0u;
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
    if (lane == 0) s_warp[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        unsigned int tot = 0u;
        #pragma unroll
        for (int w = 0; w < SCAN_WARPS; ++w) tot += s_warp[w];
        partials[blockIdx.x] = tot;
    }
}

// Pass 2: exclusive scan of the (small) tile totals with a single block.
__global__ void __launch_bounds__(PART_THREADS)
scan_tile_offsets(const unsigned int* __restrict__ partials, unsigned int* __restrict__ offsets, int count) {
    constexpr int NW = PART_THREADS / 32;
    __shared__ unsigned int s_warp[NW];
    __shared__ unsigned int s_warp_excl[NW];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int chunk = (count + PART_THREADS - 1) / PART_THREADS;
    const int begin = tid * chunk;
    const int end = (begin + chunk < count) ? (begin + chunk) : count;

    unsigned int sum = 0u;
    for (int i = begin; i < end; ++i) sum += partials[i];

    unsigned int inc = sum;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned int t = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += t;
    }
    const unsigned int w_excl = inc - sum;
    if (lane == 31) s_warp[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        const unsigned int x = (lane < NW) ? s_warp[lane] : 0u;
        unsigned int s = x;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned int t = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += t;
        }
        if (lane < NW) s_warp_excl[lane] = s - x;
    }
    __syncthreads();

    unsigned int run = s_warp_excl[warp] + w_excl;
    for (int i = begin; i < end; ++i) { offsets[i] = run; run += partials[i]; }
}

// Main kernel: tile scan in registers/shuffles, add the tile offset, single coalesced store.
__global__ void __launch_bounds__(SCAN_THREADS)
scan_kernel(const unsigned int* __restrict__ in, unsigned int* __restrict__ out,
            const unsigned int* __restrict__ offsets, long long n) {
    __shared__ unsigned int s_warp_total[SCAN_WARPS];
    __shared__ unsigned int s_warp_excl[SCAN_WARPS];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const long long base = static_cast<long long>(blockIdx.x) * SCAN_TILE + static_cast<long long>(tid) * SCAN_ITEMS;
    const unsigned int block_off = offsets[blockIdx.x];
    const bool vec = ((reinterpret_cast<unsigned long long>(in) | reinterpret_cast<unsigned long long>(out)) & 15ull) == 0ull;
    const bool full = base + SCAN_ITEMS <= n;

    unsigned int v0, v1, v2, v3;
    if (vec && full) {
        const uint4 t = *reinterpret_cast<const uint4*>(in + base);
        v0 = t.x; v1 = t.y; v2 = t.z; v3 = t.w;
    } else if (base < n) {
        v0 = (base + 0 < n) ? in[base + 0] : 0u;
        v1 = (base + 1 < n) ? in[base + 1] : 0u;
        v2 = (base + 2 < n) ? in[base + 2] : 0u;
        v3 = (base + 3 < n) ? in[base + 3] : 0u;
    } else {
        v0 = v1 = v2 = v3 = 0u;
    }

    const unsigned int s0 = v0;
    const unsigned int s1 = s0 + v1;
    const unsigned int s2 = s1 + v2;
    const unsigned int s3 = s2 + v3;   // thread total

    unsigned int inc = s3;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned int t = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += t;
    }
    const unsigned int w_excl = inc - s3;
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
        if (lane < SCAN_WARPS) s_warp_excl[lane] = s - x;
    }
    __syncthreads();

    const unsigned int off = block_off + s_warp_excl[warp] + w_excl;

    if (vec && full) {
        uint4 o4;
        o4.x = v0 + off;
        o4.y = v1 + s0 + off;
        o4.z = v2 + s1 + off;
        o4.w = v3 + s2 + off;
        *reinterpret_cast<uint4*>(out + base) = o4;
    } else if (base < n) {
        if (base + 0 < n) out[base + 0] = v0 + off;
        if (base + 1 < n) out[base + 1] = v1 + s0 + off;
        if (base + 2 < n) out[base + 2] = v2 + s1 + off;
        if (base + 3 < n) out[base + 3] = v3 + s2 + off;
    }
}

// Reduce tile totals, scan them, then write out exactly once.
inline void launch_scan(const unsigned int* in, unsigned int* out, long long n, cudaStream_t stream) {
    if (n <= 0) return;
    const long long blocks = (n + SCAN_TILE - 1) / SCAN_TILE;
    unsigned int* buf = nullptr;
    if (cudaMallocAsync(reinterpret_cast<void**>(&buf),
                        static_cast<size_t>(blocks) * 2u * sizeof(unsigned int), stream) != cudaSuccess)
        return;
    unsigned int* partials = buf;
    unsigned int* offsets = buf + blocks;
    scan_tile_sums<<<static_cast<unsigned>(blocks), SCAN_THREADS, 0, stream>>>(in, partials, n);
    scan_tile_offsets<<<1, PART_THREADS, 0, stream>>>(partials, offsets, static_cast<int>(blocks));
    scan_kernel<<<static_cast<unsigned>(blocks), SCAN_THREADS, 0, stream>>>(in, out, offsets, n);
    cudaFreeAsync(buf, stream);
}
