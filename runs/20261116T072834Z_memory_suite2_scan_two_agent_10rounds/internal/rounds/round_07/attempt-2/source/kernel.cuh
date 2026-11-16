// Device-wide inclusive prefix sum (mod 2^32). Only this file is editable.
// Round 7: round 6's single-pass decoupled look-back scan with the two selected strategies.
//  - Producer-consumer conflicts: the look-back warp probes 128 predecessors per dependent L2
//    round (four independent 64-bit probes per lane, resolved nearest-first) instead of 64, so
//    a block reaches a published prefix in ~4 rounds instead of ~7 and the other 15 warps wait
//    less at the barrier. The aggregate is still published before the walk and __nanosleep(64)
//    backoff is kept. Far groups hold older blocks, so they are already published whenever the
//    nearest group is: requiring all four costs nothing extra.
//  - Exposed load latency (synchronous loads): the tile lives in one uint4[4] array instead of a
//    separate staging array, freeing ~16 registers, so the four 128-bit __ldcs loads stay fully
//    in flight before any value is consumed at __launch_bounds__(512,3) with no spills; __stcs
//    keeps the 2 GiB stream from evicting the status words.
//  - Kept from round 5: coalesced striping, 512 threads, 4 x uint4 per thread, tile 8192,
//    epoch-tagged static status array (no per-call malloc/memset), warp-offset folding.
#pragma once
#include <cuda_runtime.h>

constexpr int SCAN_THREADS = 512;
constexpr int VEC_WIDTH = 4;                         // uint32 per uint4
constexpr int SCAN_VECS = 4;                         // uint4 per thread (4 in-flight loads)
constexpr int SCAN_SEG = SCAN_THREADS * VEC_WIDTH;   // 2048 elements per segment
constexpr int SCAN_TILE = SCAN_VECS * SCAN_SEG;      // 8192 elements per block
constexpr int SCAN_WARPS = SCAN_THREADS / 32;        // 16
constexpr int SEG_VECS = SCAN_SEG / VEC_WIDTH;       // uint4 per segment (= SCAN_THREADS)
constexpr int PROBE_GROUPS = 4;                      // independent probes per lane
constexpr int PROBE_SPAN = 32 * PROBE_GROUPS;        // 128 predecessors probed per round

constexpr unsigned int FLAG_AGGREGATE = 1u;
constexpr unsigned int FLAG_PREFIX = 2u;
constexpr unsigned int STATE_MASK = 3u;
constexpr unsigned int EPOCH_MAX = 1u << 30;

constexpr int STATUS_CAP = 1 << 19;                  // static status slots (covers n up to 2^32)

__device__ unsigned long long g_scan_status[STATUS_CAP];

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

// Cheap backoff so a waiting look-back warp stops issuing back-to-back L2 probes.
__device__ __forceinline__ void scan_backoff() {
#if __CUDA_ARCH__ >= 700
    __nanosleep(64);
#endif
}

__device__ __forceinline__ bool scan_ready(unsigned long long w, unsigned int epoch) {
    const unsigned int f = static_cast<unsigned int>(w >> 32);
    return f != 0u && (f >> 2) == epoch;
}

// Sum the aggregates of all predecessors until an already-resolved prefix is reached.
// Four independent 64-bit probes per lane cover 128 blocks per dependent L2 round and are
// resolved nearest group first, so the walk stops at the closest published prefix.
__device__ __forceinline__ unsigned int scan_lookback(const volatile unsigned long long* st,
                                                      unsigned int bid, unsigned int epoch,
                                                      int lane) {
    unsigned int running = 0u;
    int base = static_cast<int>(bid) - 1 - lane;   // near-group index for this lane
    for (;;) {
        unsigned long long w[PROBE_GROUPS];
        for (;;) {                                  // wait until all four groups are published
            bool ready = true;
            #pragma unroll
            for (int g = 0; g < PROBE_GROUPS; ++g) {
                const int i = base - 32 * g;
                if (i >= 0) {
                    w[g] = st[i];
                    if (!scan_ready(w[g], epoch)) ready = false;
                } else {
                    w[g] = 0ull;
                }
            }
            if (ready) break;
            scan_backoff();
        }
        bool done = false;
        #pragma unroll
        for (int g = 0; g < PROBE_GROUPS; ++g) {
            const int i = base - 32 * g;
            const unsigned int f = static_cast<unsigned int>(w[g] >> 32);
            const bool p = (i < 0) || ((f & STATE_MASK) == FLAG_PREFIX);
            const unsigned int m = __ballot_sync(0xffffffffu, p);
            if (m != 0u) {
                const int first = __ffs(static_cast<int>(m)) - 1;   // nearest prefix
                running += __reduce_add_sync(0xffffffffu,
                                             (lane <= first) ? static_cast<unsigned int>(w[g]) : 0u);
                done = true;
                break;
            }
            running += __reduce_add_sync(0xffffffffu, static_cast<unsigned int>(w[g]));
        }
        if (done) break;
        base -= PROBE_SPAN;
    }
    return running;
}

// Main kernel: one 8K tile per block, coalesced single read and single write.
__global__ void __launch_bounds__(SCAN_THREADS, 3)
scan_kernel(const unsigned int* __restrict__ in, unsigned int* __restrict__ out,
            unsigned long long* __restrict__ status, long long n, unsigned int epoch) {
    __shared__ unsigned int s_warp[SCAN_VECS][SCAN_WARPS];  // warp totals, then per-warp offsets
    __shared__ unsigned int s_seg_off[SCAN_VECS];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const long long tile_base = static_cast<long long>(blockIdx.x) * SCAN_TILE;
    const bool vec = ((reinterpret_cast<unsigned long long>(in) |
                       reinterpret_cast<unsigned long long>(out)) & 15ull) == 0ull;
    const bool full = (tile_base + SCAN_TILE <= n);

    // Coalesced: for fixed k consecutive threads read consecutive 16 B chunks; the 4 streaming
    // loads are issued before the first value is consumed.
    uint4 t[SCAN_VECS];
    if (vec && full) {
        const uint4* src = reinterpret_cast<const uint4*>(in + tile_base) + tid;
        #pragma unroll
        for (int k = 0; k < SCAN_VECS; ++k) t[k] = __ldcs(src + k * SEG_VECS);
    } else {
        #pragma unroll
        for (int k = 0; k < SCAN_VECS; ++k) {
            const long long idx = tile_base + static_cast<long long>(k) * SCAN_SEG
                                  + static_cast<long long>(tid) * VEC_WIDTH;
            t[k].x = (idx + 0 < n) ? in[idx + 0] : 0u;
            t[k].y = (idx + 1 < n) ? in[idx + 1] : 0u;
            t[k].z = (idx + 2 < n) ? in[idx + 2] : 0u;
            t[k].w = (idx + 3 < n) ? in[idx + 3] : 0u;
        }
    }

    // Sequential scan inside the thread per segment, then a shuffle-only warp scan. The thread's
    // exclusive offset is folded straight into t[] so no offset registers survive to the store.
    #pragma unroll
    for (int k = 0; k < SCAN_VECS; ++k) {
        t[k].y += t[k].x;
        t[k].z += t[k].y;
        t[k].w += t[k].z;
        const unsigned int tsum = t[k].w;
        const unsigned int inc = scan_warp_inclusive(tsum, lane);
        const unsigned int wexcl = inc - tsum;
        if (lane == 31) s_warp[k][warp] = inc;
        t[k].x += wexcl;
        t[k].y += wexcl;
        t[k].z += wexcl;
        t[k].w += wexcl;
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
        const unsigned int block_total = acc;  // every lane of warp 0 agrees

        volatile unsigned long long* st = reinterpret_cast<volatile unsigned long long*>(status);
        const unsigned int bid = blockIdx.x;
        const unsigned int flag_agg = (epoch << 2) | FLAG_AGGREGATE;
        const unsigned int flag_pfx = (epoch << 2) | FLAG_PREFIX;

        unsigned int running = 0u;
        if (bid == 0u) {
            if (lane == 0) st[0] = scan_pack(block_total, flag_pfx);
        } else {
            // Publish the aggregate first so successors never wait on our walk, then look back.
            if (lane == 0) st[bid] = scan_pack(block_total, flag_agg);
            running = scan_lookback(st, bid, epoch, lane);
            if (lane == 0) st[bid] = scan_pack(running + block_total, flag_pfx);
        }
        // Fold the block offset into the per-(segment,warp) offsets: the store phase then needs a
        // single shared read per segment and no extra registers.
        __syncwarp();
        if (lane < SCAN_WARPS) {
            #pragma unroll
            for (int k = 0; k < SCAN_VECS; ++k) s_warp[k][lane] += running + s_seg_off[k];
        }
    }
    __syncthreads();

    if (vec && full) {
        uint4* dst = reinterpret_cast<uint4*>(out + tile_base) + tid;
        #pragma unroll
        for (int k = 0; k < SCAN_VECS; ++k) {
            const unsigned int o = s_warp[k][warp];
            uint4 o4;
            o4.x = t[k].x + o;
            o4.y = t[k].y + o;
            o4.z = t[k].z + o;
            o4.w = t[k].w + o;
            __stcs(dst + k * SEG_VECS, o4);
        }
    } else {
        #pragma unroll
        for (int k = 0; k < SCAN_VECS; ++k) {
            const unsigned int o = s_warp[k][warp];
            const long long idx = tile_base + static_cast<long long>(k) * SCAN_SEG
                                  + static_cast<long long>(tid) * VEC_WIDTH;
            if (idx + 0 < n) out[idx + 0] = t[k].x + o;
            if (idx + 1 < n) out[idx + 1] = t[k].y + o;
            if (idx + 2 < n) out[idx + 2] = t[k].z + o;
            if (idx + 3 < n) out[idx + 3] = t[k].w + o;
        }
    }
}

// One pass over the data: coalesced tile scan, cross-block look-back, single store.
inline void launch_scan(const unsigned int* in, unsigned int* out, long long n, cudaStream_t stream) {
    if (n <= 0) return;
    const long long blocks = (n + SCAN_TILE - 1) / SCAN_TILE;
    static unsigned long long* s_status = nullptr;
    static unsigned int s_epoch = 0u;

    unsigned long long* status = nullptr;
    unsigned int epoch = 0u;

    if (blocks <= static_cast<long long>(STATUS_CAP)) {
        if (s_status == nullptr) {
            void* p = nullptr;
            if (cudaGetSymbolAddress(&p, g_scan_status) == cudaSuccess)
                s_status = reinterpret_cast<unsigned long long*>(p);
        }
        if (s_status != nullptr) {
            if (s_epoch + 1u >= EPOCH_MAX) {  // epoch tag would wrap: clear the buffer once
                if (cudaMemsetAsync(s_status, 0, sizeof(unsigned long long) * STATUS_CAP, stream) != cudaSuccess)
                    return;
                s_epoch = 0u;
            }
            epoch = ++s_epoch;
            status = s_status;
        }
    }

    if (status == nullptr) {
        // Fallback for very large n (or a failed symbol lookup): allocate and clear per call.
        const size_t bytes = static_cast<size_t>(blocks) * sizeof(unsigned long long);
        if (cudaMallocAsync(reinterpret_cast<void**>(&status), bytes, stream) != cudaSuccess) return;
        if (cudaMemsetAsync(status, 0, bytes, stream) != cudaSuccess) {
            cudaFreeAsync(status, stream);
            return;
        }
        scan_kernel<<<static_cast<unsigned>(blocks), SCAN_THREADS, 0, stream>>>(in, out, status, n, epoch);
        cudaFreeAsync(status, stream);
        return;
    }

    scan_kernel<<<static_cast<unsigned>(blocks), SCAN_THREADS, 0, stream>>>(in, out, status, n, epoch);
}
