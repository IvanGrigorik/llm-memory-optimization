// Device-wide inclusive prefix sum (mod 2^32). Only this file is editable.
// Round 3: same single-pass decoupled look-back scan as round 2, but the tile layout is now
// "striped" so threadIdx.x walks the contiguous dimension: every global load and store is a
// fully coalesced 128-bit access. (Round 2 gave each thread 16 *contiguous* elements, i.e. a
// 64 B stride between neighbouring lanes -> ~8x the ideal sectors per request.)
// The tile is SCAN_VECS = 4 segments of SCAN_THREADS*4 elements; each segment is scanned
// independently (in-register, warp shuffles, one warp-0 pass) and warp 0 folds the 4 segment
// totals together before the look-back, so the element order is still the true index order.
// Cross-block exchange is unchanged and minimal: one packed 64-bit status word per block
// (value | flag), warp 0 probes 32 predecessors at a time with volatile 64-bit loads and
// __reduce_add_sync until it meets an already-resolved prefix.
#pragma once
#include <cuda_runtime.h>

constexpr int SCAN_THREADS = 512;
constexpr int VEC_WIDTH = 4;                          // uint32 per uint4
constexpr int SCAN_VECS = 4;                          // uint4 per thread
constexpr int SCAN_SEG = SCAN_THREADS * VEC_WIDTH;    // 2048 elements per segment
constexpr int SCAN_TILE = SCAN_VECS * SCAN_SEG;       // 8192 elements per block
constexpr int SCAN_WARPS = SCAN_THREADS / 32;

constexpr unsigned int FLAG_AGGREGATE = 1u;
constexpr unsigned int FLAG_PREFIX = 2u;

__device__ __forceinline__ unsigned long long scan_pack(unsigned int value, unsigned int flag) {
    return (static_cast<unsigned long long>(flag) << 32) | static_cast<unsigned long long>(value);
}

__device__ __forceinline__ unsigned int scan_warp_inclusive(unsigned int x, int lane) {
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned int t = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += t;
    }
    return x;
}

// Main kernel: one tile per block, coalesced single read and single write.
__global__ void __launch_bounds__(SCAN_THREADS)
scan_kernel(const unsigned int* __restrict__ in, unsigned int* __restrict__ out,
            unsigned long long* __restrict__ status, long long n) {
    __shared__ unsigned int s_warp[SCAN_VECS][SCAN_WARPS];  // warp totals, then exclusive offsets
    __shared__ unsigned int s_seg_off[SCAN_VECS];
    __shared__ unsigned int s_block_off;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const long long tile_base = static_cast<long long>(blockIdx.x) * SCAN_TILE;
    const bool vec = ((reinterpret_cast<unsigned long long>(in) | reinterpret_cast<unsigned long long>(out)) & 15ull) == 0ull;
    const bool full = (tile_base + SCAN_TILE <= n);

    // Coalesced: for fixed k, consecutive threads read consecutive 16 B chunks.
    unsigned int v[SCAN_VECS][VEC_WIDTH];
    if (vec && full) {
        uint4 t[SCAN_VECS];
        #pragma unroll
        for (int k = 0; k < SCAN_VECS; ++k)
            t[k] = *reinterpret_cast<const uint4*>(in + tile_base + k * SCAN_SEG + tid * VEC_WIDTH);
        #pragma unroll
        for (int k = 0; k < SCAN_VECS; ++k) {
            v[k][0] = t[k].x;
            v[k][1] = t[k].y;
            v[k][2] = t[k].z;
            v[k][3] = t[k].w;
        }
    } else {
        #pragma unroll
        for (int k = 0; k < SCAN_VECS; ++k) {
            const long long idx = tile_base + static_cast<long long>(k) * SCAN_SEG + tid * VEC_WIDTH;
            #pragma unroll
            for (int j = 0; j < VEC_WIDTH; ++j)
                v[k][j] = (idx + j < n) ? in[idx + j] : 0u;
        }
    }

    // Sequential scan inside the thread, per segment (wrapping unsigned arithmetic).
    unsigned int tsum[SCAN_VECS];
    unsigned int wexcl[SCAN_VECS];
    #pragma unroll
    for (int k = 0; k < SCAN_VECS; ++k) {
        #pragma unroll
        for (int j = 1; j < VEC_WIDTH; ++j) v[k][j] += v[k][j - 1];
        tsum[k] = v[k][VEC_WIDTH - 1];
    }

    // Warp scan of the per-thread segment totals (shuffle only, no shared-memory tree).
    #pragma unroll
    for (int k = 0; k < SCAN_VECS; ++k) {
        const unsigned int inc = scan_warp_inclusive(tsum[k], lane);
        wexcl[k] = inc - tsum[k];
        if (lane == 31) s_warp[k][warp] = inc;
    }
    __syncthreads();

    if (warp == 0) {
        // Per-segment block scan of the 16 warp totals, then fold the 4 segment totals.
        unsigned int seg_tot[SCAN_VECS];
        #pragma unroll
        for (int k = 0; k < SCAN_VECS; ++k) {
            const unsigned int x = (lane < SCAN_WARPS) ? s_warp[k][lane] : 0u;
            const unsigned int s = scan_warp_inclusive(x, lane);
            if (lane < SCAN_WARPS) s_warp[k][lane] = s - x;  // per-warp exclusive offsets
            seg_tot[k] = __shfl_sync(0xffffffffu, s, SCAN_WARPS - 1);
        }
        unsigned int acc = 0u;
        #pragma unroll
        for (int k = 0; k < SCAN_VECS; ++k) {
            if (lane == 0) s_seg_off[k] = acc;
            acc += seg_tot[k];
        }
        const unsigned int block_total = acc;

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

    unsigned int off[SCAN_VECS];
    #pragma unroll
    for (int k = 0; k < SCAN_VECS; ++k)
        off[k] = s_block_off + s_seg_off[k] + s_warp[k][warp] + wexcl[k];

    if (vec && full) {
        #pragma unroll
        for (int k = 0; k < SCAN_VECS; ++k) {
            uint4 o4;
            o4.x = v[k][0] + off[k];
            o4.y = v[k][1] + off[k];
            o4.z = v[k][2] + off[k];
            o4.w = v[k][3] + off[k];
            *reinterpret_cast<uint4*>(out + tile_base + k * SCAN_SEG + tid * VEC_WIDTH) = o4;
        }
    } else {
        #pragma unroll
        for (int k = 0; k < SCAN_VECS; ++k) {
            const long long idx = tile_base + static_cast<long long>(k) * SCAN_SEG + tid * VEC_WIDTH;
            #pragma unroll
            for (int j = 0; j < VEC_WIDTH; ++j)
                if (idx + j < n) out[idx + j] = v[k][j] + off[k];
        }
    }
}

// One pass over the data: coalesced tile scan, look-back for the block offset, single store.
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
