// Device-wide inclusive prefix sum (mod 2^32) of unsigned ints, single pass over the data.
// Round 1 changes vs the baseline:
//  * Fused the separate `add_tile_offsets` pass into the scan kernel with a decoupled look-back
//    chain, so the 1 GiB output is no longer re-read and re-written (4 GiB -> 2 GiB of DRAM traffic).
//  * Every global access is a 16-byte uint4 transaction, thread-contiguous, so each warp instruction
//    covers 512 contiguous bytes (fully coalesced, no half-used sectors).
//  * The Blelloch tree in shared memory (strided indices -> bank conflicts, 10 __syncthreads) is
//    replaced by warp-shuffle scans plus a linear per-warp array (conflict-free / broadcast only).
#pragma once
#include <cuda_runtime.h>

constexpr int SCAN_THREADS = 512;
constexpr int SCAN_ITEMS = 4;                         // one uint4 per thread
constexpr int SCAN_TILE = SCAN_THREADS * SCAN_ITEMS;  // elements per block
constexpr int SCAN_WARPS = SCAN_THREADS / 32;

// status word: low 32 bits = value, high 32 bits = flag (0 = invalid, 1 = block aggregate, 2 = inclusive prefix)
__device__ __forceinline__ unsigned long long scan_status(unsigned int flag, unsigned int value) {
    return (static_cast<unsigned long long>(flag) << 32) | static_cast<unsigned long long>(value);
}

__global__ void __launch_bounds__(SCAN_THREADS)
scan_kernel(const unsigned int* __restrict__ in, unsigned int* __restrict__ out,
            unsigned long long* __restrict__ status, long long n) {
    __shared__ unsigned int s_warp_total[SCAN_WARPS];
    __shared__ unsigned int s_warp_excl[SCAN_WARPS];
    __shared__ unsigned int s_block_total;
    __shared__ unsigned int s_block_excl;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const unsigned int bx = blockIdx.x;
    const long long base = static_cast<long long>(bx) * SCAN_TILE + static_cast<long long>(tid) * SCAN_ITEMS;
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

    // per-thread sequential (inclusive) scan of its 4 contiguous values
    const unsigned int s0 = v0;
    const unsigned int s1 = s0 + v1;
    const unsigned int s2 = s1 + v2;
    const unsigned int s3 = s2 + v3;   // thread total

    // warp-level inclusive scan of the thread totals -> exclusive prefix inside the warp
    unsigned int wincl = s3;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned int t = __shfl_up_sync(0xffffffffu, wincl, o);
        if (lane >= o) wincl += t;
    }
    const unsigned int w_excl = wincl - s3;
    if (lane == 31) s_warp_total[warp] = wincl;
    __syncthreads();

    // scan of the per-warp totals (SCAN_WARPS <= 32, done by warp 0)
    if (warp == 0) {
        const unsigned int x = (lane < SCAN_WARPS) ? s_warp_total[lane] : 0u;
        unsigned int inc = x;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const unsigned int t = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += t;
        }
        if (lane < SCAN_WARPS) s_warp_excl[lane] = inc - x;
        if (lane == SCAN_WARPS - 1) s_block_total = inc;
    }
    __syncthreads();

    const unsigned int block_total = s_block_total;

    // decoupled look-back: warp 0 publishes this tile's aggregate, then walks back over the
    // status words of earlier tiles until it hits a published inclusive prefix.
    if (warp == 0) {
        volatile unsigned long long* st = status;
        unsigned int excl = 0u;
        if (bx == 0u) {
            if (lane == 0) st[0] = scan_status(2u, block_total);
        } else {
            if (lane == 0) st[bx] = scan_status(1u, block_total);
            int lookback = static_cast<int>(bx) - 1;
            while (lookback >= 0) {
                const int idx = lookback - lane;
                unsigned int flag, val;
                do {
                    if (idx >= 0) {
                        const unsigned long long w = st[idx];
                        flag = static_cast<unsigned int>(w >> 32);
                        val = static_cast<unsigned int>(w);
                    } else {
                        flag = 2u; val = 0u;   // no earlier tile: behaves as a zero prefix
                    }
                } while (__any_sync(0xffffffffu, flag == 0u));

                unsigned int inc = val;
                #pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const unsigned int t = __shfl_up_sync(0xffffffffu, inc, o);
                    if (lane >= o) inc += t;
                }
                const unsigned int pmask = __ballot_sync(0xffffffffu, flag == 2u);
                if (pmask != 0u) {
                    const int l = 31 - __clz(pmask);   // furthest-back prefix found -> stop
                    excl += __shfl_sync(0xffffffffu, inc, l);
                    break;
                }
                excl += __shfl_sync(0xffffffffu, inc, 31);
                lookback -= 32;
            }
            if (lane == 0) st[bx] = scan_status(2u, excl + block_total);
        }
        if (lane == 0) s_block_excl = excl;
    }
    __syncthreads();

    const unsigned int off = s_block_excl + s_warp_excl[warp] + w_excl;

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

// One kernel launch for the whole array; `status` holds one 64-bit flag/value word per tile.
inline void launch_scan(const unsigned int* in, unsigned int* out, long long n, cudaStream_t stream) {
    if (n <= 0) return;
    const long long blocks = (n + SCAN_TILE - 1) / SCAN_TILE;
    const size_t status_bytes = static_cast<size_t>(blocks) * sizeof(unsigned long long);
    unsigned long long* status = nullptr;
    if (cudaMallocAsync(reinterpret_cast<void**>(&status), status_bytes, stream) != cudaSuccess) return;
    cudaMemsetAsync(status, 0, status_bytes, stream);
    scan_kernel<<<static_cast<unsigned>(blocks), SCAN_THREADS, 0, stream>>>(in, out, status, n);
    cudaFreeAsync(status, stream);
}
