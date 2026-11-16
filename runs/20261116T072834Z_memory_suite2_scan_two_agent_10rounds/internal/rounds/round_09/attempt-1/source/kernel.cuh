// Device-wide inclusive prefix sum (mod 2^32). Only this file is editable.
// Round 9: round 8's single-pass decoupled look-back scan, with the status-walk latency pulled
// off the critical path.
//  - Producer-consumer conflicts: warp 0 issues its nearest 32 status probes BEFORE the first
//    __syncthreads(), so that L2 round trip overlaps the intra-block scan plus the barrier. The
//    words are staged in shared memory (no register live range across the barrier) and the walk
//    re-probes only the lanes that did not yet carry this epoch. Nearest-first early exit, rdy
//    mask caching, aggregate-published-before-walk and the __nanosleep backoff are kept.
//  - Exposed load latency: the four 128-bit __ldcs loads are still issued back-to-back before any
//    value is consumed; the status probe was the remaining latency between the barrier and the
//    first store, and it now overlaps the barrier instead of following it.
//  - Kept: coalesced striping, 512 threads, 4 x uint4 per thread, tile 8192, __stcs,
//    __launch_bounds__(512,3), epoch-tagged static status array, scalar guarded tail path, no
//    per-call malloc/memset.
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
// Four independent 64-bit probes per lane cover 128 blocks per dependent L2 round, resolved
// nearest-first, and pre[] already holds this lane's nearest word (probed before the barrier).
__device__ __forceinline__ unsigned int scan_lookback(const volatile unsigned long long* st,
                                                      unsigned int bid, unsigned int epoch,
                                                      int lane, unsigned long long pre) {
    unsigned int running = 0u;
    int base = static_cast<int>(bid) - 1 - lane;   // near-group index for this lane
    unsigned long long w[PROBE_GROUPS];
    unsigned int rdy_mask = 0u;                    // bit g: w[g] carries a word of this epoch
    if (scan_ready(pre, epoch)) {                  // prefetched before the barrier
        w[0] = pre;
        rdy_mask = 1u;
    }

    for (;;) {
        // One independent probe per group, all in flight together; skip lanes already known good.
        #pragma unroll
        for (int g = 0; g < PROBE_GROUPS; ++g) {
            if (((rdy_mask >> g) & 1u) == 0u) {
                const int i = base - 32 * g;
                if (i < 0) {
                    w[g] = 0ull;
                    rdy_mask |= (1u << g);
                } else {
                    w[g] = st[i];
                    if (scan_ready(w[g], epoch)) rdy_mask |= (1u << g);
                }
            }
        }
        unsigned int acc = 0u;
        bool done = false;
        bool advanced = true;
        #pragma unroll
        for (int g = 0; g < PROBE_GROUPS; ++g) {
            const int i = base - 32 * g;
            const bool rdy = ((rdy_mask >> g) & 1u) != 0u;
            const unsigned int f = static_cast<unsigned int>(w[g] >> 32);
            const bool pfx = rdy && ((i < 0) || ((f & STATE_MASK) == FLAG_PREFIX));
            const unsigned int mp = __ballot_sync(0xffffffffu, pfx);
            const unsigned int mr = __ballot_sync(0xffffffffu, rdy);
            if (mp != 0u) {
                const int first = __ffs(static_cast<int>(mp)) - 1;   // nearest prefix
                const unsigned int need = (1u << first) - 1u;        // nearer lanes to sum
                if ((mr & need) == need) {
                    acc += __reduce_add_sync(0xffffffffu,
                                             (lane <= first) ? static_cast<unsigned int>(w[g]) : 0u);
                    done = true;
                    break;
                }
                advanced = false;   // a nearer predecessor is still unpublished: retry
                break;
            }
            if (mr != 0xffffffffu) { advanced = false; break; }   // group not fully published
            acc += __reduce_add_sync(0xffffffffu, static_cast<unsigned int>(w[g]));
        }
        if (done) { running += acc; break; }
        if (advanced) {
            running += acc;
            base -= PROBE_SPAN;      // whole window was aggregates: move to older blocks
            rdy_mask = 0u;
        } else {
            scan_backoff();
        }
    }
    return running;
}

// Main kernel: one 8K tile per block, coalesced single read and single write.
__global__ void __launch_bounds__(SCAN_THREADS, 3)
scan_kernel(const unsigned int* __restrict__ in, unsigned int* __restrict__ out,
            unsigned long long* __restrict__ status, long long n, unsigned int epoch) {
    __shared__ unsigned int s_warp[SCAN_VECS][SCAN_WARPS];  // warp totals, then per-warp offsets
    __shared__ unsigned int s_seg_off[SCAN_VECS];
    __shared__ unsigned long long s_pre[32];                // warp 0's prefetched status words

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const unsigned int bid = blockIdx.x;
    const long long tile_base = static_cast<long long>(bid) * SCAN_TILE;
    const bool vec = ((reinterpret_cast<unsigned long long>(in) |
                       reinterpret_cast<unsigned long long>(out)) & 15ull) == 0ull;
    const bool full = (tile_base + SCAN_TILE <= n);
    const bool fast = vec && full;

    // Coalesced: for fixed k consecutive threads read consecutive 16 B chunks; the 4 streaming
    // loads are issued before the first value is consumed.
    uint4 t[SCAN_VECS];
    if (fast) {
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

    volatile unsigned long long* st = reinterpret_cast<volatile unsigned long long*>(status);

    // Producer-consumer: warp 0 probes its nearest 32 status words here so the L2 round trip is
    // overlapped with the intra-block scan and the barrier rather than paid inside the walk.
    // Words are staged in shared memory, so nothing extra stays live across the barrier.
    if (warp == 0 && bid > 0u) {
        const int pi = static_cast<int>(bid) - 1 - lane;
        s_pre[lane] = (pi >= 0) ? st[pi] : scan_pack(0u, (epoch << 2) | FLAG_PREFIX);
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

        const unsigned int flag_agg = (epoch << 2) | FLAG_AGGREGATE;
        const unsigned int flag_pfx = (epoch << 2) | FLAG_PREFIX;

        unsigned int running = 0u;
        if (bid == 0u) {
            if (lane == 0) st[0] = scan_pack(block_total, flag_pfx);
        } else {
            // Publish the aggregate first so successors never wait on our walk, then look back.
            if (lane == 0) st[bid] = scan_pack(block_total, flag_agg);
            running = scan_lookback(st, bid, epoch, lane, s_pre[lane]);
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

    if (fast) {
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
