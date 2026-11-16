// Device-wide inclusive prefix sum (mod 2^32). Only this file is editable.
// Round 5: round 2's single-pass decoupled look-back scan, with the two selected strategies.
//  - Producer-consumer conflicts: the look-back warp no longer hammers L2 while it waits (nanosleep
//    backoff on a failed probe), and each thread folds its own segment offset into its loaded values
//    so the store phase needs one shared read and holds no extra offset registers (3 blocks/SM).
//  - Global atomics / cross-block exchange: hierarchical shuffle -> shared -> ONE packed 64-bit
//    (value|flag) status word per block; the 256 KB status array stays in L2. Flags carry an epoch
//    tag, so a static device buffer is reused by every call: no cudaMallocAsync and no
//    cudaMemsetAsync in the timed path.
//  - Kept from round 3: coalesced striping (threadIdx.x walks the contiguous dimension), 512
//    threads, 4 x uint4 per thread, tile 8192, __launch_bounds__(512,3).
#pragma once
#include <cuda_runtime.h>

constexpr int SCAN_THREADS = 512;
constexpr int VEC_WIDTH = 4;                         // uint32 per uint4
constexpr int SCAN_VECS = 4;                         // uint4 per thread (4 in-flight loads)
constexpr int SCAN_SEG = SCAN_THREADS * VEC_WIDTH;   // 2048 elements per segment
constexpr int SCAN_TILE = SCAN_VECS * SCAN_SEG;      // 8192 elements per block
constexpr int SCAN_WARPS = SCAN_THREADS / 32;        // 16
constexpr int SEG_VECS = SCAN_SEG / VEC_WIDTH;       // uint4 per segment (= SCAN_THREADS)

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

// Spin until status[idx] holds a word published by the current call (matching epoch tag).
__device__ __forceinline__ unsigned long long scan_wait(const volatile unsigned long long* st,
                                                        int idx, unsigned int epoch) {
    for (;;) {
        const unsigned long long w = st[idx];
        const unsigned int flag = static_cast<unsigned int>(w >> 32);
        if (flag != 0u && (flag >> 2) == epoch) return w;
        scan_backoff();
    }
}

// Main kernel: one 8K tile per block, coalesced single read and single write.
__global__ void __launch_bounds__(SCAN_THREADS, 3)
scan_kernel(const unsigned int* __restrict__ in, unsigned int* __restrict__ out,
            unsigned long long* __restrict__ status, long long n, unsigned int epoch) {
    __shared__ unsigned int s_warp[SCAN_VECS][SCAN_WARPS];  // warp totals, then final per-warp offsets
    __shared__ unsigned int s_seg_off[SCAN_VECS];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const long long tile_base = static_cast<long long>(blockIdx.x) * SCAN_TILE;
    const bool vec = ((reinterpret_cast<unsigned long long>(in) |
                       reinterpret_cast<unsigned long long>(out)) & 15ull) == 0ull;
    const bool full = (tile_base + SCAN_TILE <= n);

    // Coalesced: for fixed k consecutive threads read consecutive 16 B chunks; the 4 loads are
    // issued before the first value is consumed.
    unsigned int v[SCAN_VECS][VEC_WIDTH];
    if (vec && full) {
        const uint4* src = reinterpret_cast<const uint4*>(in + tile_base) + tid;
        uint4 t[SCAN_VECS];
        #pragma unroll
        for (int k = 0; k < SCAN_VECS; ++k) t[k] = src[k * SEG_VECS];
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
            const long long idx = tile_base + static_cast<long long>(k) * SCAN_SEG
                                  + static_cast<long long>(tid) * VEC_WIDTH;
            #pragma unroll
            for (int j = 0; j < VEC_WIDTH; ++j)
                v[k][j] = (idx + j < n) ? in[idx + j] : 0u;
        }
    }

    // Sequential scan inside the thread per segment, then a shuffle-only warp scan. The thread's
    // exclusive offset is folded straight into v[][] so no offset registers survive to the store.
    #pragma unroll
    for (int k = 0; k < SCAN_VECS; ++k) {
        #pragma unroll
        for (int j = 1; j < VEC_WIDTH; ++j) v[k][j] += v[k][j - 1];
        const unsigned int tsum = v[k][VEC_WIDTH - 1];
        const unsigned int inc = scan_warp_inclusive(tsum, lane);
        const unsigned int wexcl = inc - tsum;
        if (lane == 31) s_warp[k][warp] = inc;
        #pragma unroll
        for (int j = 0; j < VEC_WIDTH; ++j) v[k][j] += wexcl;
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
            // Publish the aggregate first so successors can already use it, then look back.
            if (lane == 0) st[bid] = scan_pack(block_total, flag_agg);
            int idx = static_cast<int>(bid) - 1 - lane;
            for (;;) {
                unsigned int val = 0u;
                unsigned int state = FLAG_PREFIX;
                if (idx >= 0) {
                    const unsigned long long w = scan_wait(st, idx, epoch);
                    val = static_cast<unsigned int>(w);
                    state = static_cast<unsigned int>(w >> 32) & STATE_MASK;
                }
                const unsigned int pfx = __ballot_sync(0xffffffffu, state == FLAG_PREFIX);
                if (pfx != 0u) {
                    const int first = __ffs(static_cast<int>(pfx)) - 1;  // nearest prefix
                    running += __reduce_add_sync(0xffffffffu, (lane <= first) ? val : 0u);
                    break;
                }
                running += __reduce_add_sync(0xffffffffu, val);
                idx -= 32;
            }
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
            o4.x = v[k][0] + o;
            o4.y = v[k][1] + o;
            o4.z = v[k][2] + o;
            o4.w = v[k][3] + o;
            dst[k * SEG_VECS] = o4;
        }
    } else {
        #pragma unroll
        for (int k = 0; k < SCAN_VECS; ++k) {
            const unsigned int o = s_warp[k][warp];
            const long long idx = tile_base + static_cast<long long>(k) * SCAN_SEG
                                  + static_cast<long long>(tid) * VEC_WIDTH;
            #pragma unroll
            for (int j = 0; j < VEC_WIDTH; ++j)
                if (idx + j < n) out[idx + j] = v[k][j] + o;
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
