
// Round 13 = round 10 (0.5305 ms, DRAM read 96.7 % of peak, DRAM active 97.2 %, 40 regs,
// ideal sectors) with the last in-kernel fixed cost removed: the epilogue.
//
//  * The 16 split-K partials of a column slot now live inside ONE warp instead of one per
//    warp, so the reduction is a 16-lane butterfly of __shfl_down_sync.  The block-wide
//    __syncthreads(), the 16 KB shared partial buffer, the 2 shared stores and the 8 shared
//    reads per output column are all gone: ZERO barriers, ZERO shared memory.
//    Each warp therefore retires as soon as its own 16 k groups are done; no warp waits for
//    the slowest warp of the block.
//
//  * Thread mapping (the crux): lane = tid & 31, warp = tid >> 5,
//        s = 2*warp + (lane >> 4)   column slot 0..31   (columns n0 + 8s .. +8)
//        g = lane & 15              k group   0..15     (16 rows per chunk, rows 256j + 16g)
//    Coverage is exact: 16 warps x 2 halves = 32 slots, x 16 groups x 16 rows = 256 rows per
//    chunk, x 32 chunks = 8192 = K, and 112 blocks x 256 columns = 28672 = N.
//
//  * Unchanged from round 10: BN = 256, NB = 112 blocks (one balanced wave, 1 block/SM),
//    THREADS = 512, VEC = 8, UNROLL = 16, ASTEP = 256, NCHUNK = 32, __ldcs int4 B loads
//    (evict-first, B is read once), __ldg int4 A broadcast straight from L1 (no staging,
//    no prologue barrier), accum8 = __half22float2 + 8 FP32 fmaf, __stcs C stores,
//    __restrict__ pointers, single launch, no atomics, no DRAM partials, no device state.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace gemm_decode {
constexpr int M = 1, N = 28672, K = 8192;   // the only shape this kernel must handle

constexpr int VEC     = 8;                   // halves per thread per k row -> one 16 B load
constexpr int BN      = 256;                 // contiguous columns owned by one block
constexpr int NB      = N / BN;              // 112 column blocks (grid.x) = one balanced wave
constexpr int THREADS = 512;                 // 16 warps; one block per SM
constexpr int NSLOT   = BN / VEC;            // 32 column slots = 16 warps x 2 half-warps
constexpr int KGRP    = 16;                  // k groups, all 16 inside one warp (lane & 15)
constexpr int KC      = K / KGRP;            // 512 k rows per thread
constexpr int UNROLL  = 16;                  // consecutive k rows per iteration
constexpr int ASTEP   = KGRP * UNROLL;       // 256 k rows per chunk
constexpr int NCHUNK  = K / ASTEP;           // 32 chunks over K

static_assert(N % BN == 0, "N must tile exactly");
static_assert(NSLOT * VEC == BN, "one 16 B chunk per slot");
static_assert(NSLOT * KGRP == THREADS, "thread grid must tile");
static_assert(KGRP * UNROLL == ASTEP, "chunk = groups x rows");
static_assert(K % ASTEP == 0, "chunks must tile K");
static_assert(KC == NCHUNK * UNROLL, "k loop must be exact");
static_assert(ASTEP * (NCHUNK - 1) + UNROLL * (KGRP - 1) + UNROLL == K, "A rows in range");
static_assert(KGRP == 16, "shuffle butterfly assumes 16 k groups inside one warp");
static_assert(NSLOT == 2 * (THREADS / 32), "slots = 2 per warp");
}  // namespace gemm_decode

struct Acc8 { float a0, a1, a2, a3, a4, a5, a6, a7; };

// Unpack one 16 B (8 halves) register payload and fold it into 8 FP32 accumulators.
__device__ __forceinline__ void accum8(Acc8& c, float a, const int4& r) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&r.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&r.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&r.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&r.w));
    c.a0 = fmaf(a, f0.x, c.a0);
    c.a1 = fmaf(a, f0.y, c.a1);
    c.a2 = fmaf(a, f1.x, c.a2);
    c.a3 = fmaf(a, f1.y, c.a3);
    c.a4 = fmaf(a, f2.x, c.a4);
    c.a5 = fmaf(a, f2.y, c.a5);
    c.a6 = fmaf(a, f3.x, c.a6);
    c.a7 = fmaf(a, f3.y, c.a7);
}

// Writes its 256 columns of C directly: barrier-free, shared-memory-free split-K reduction.
__global__ void __launch_bounds__(gemm_decode::THREADS)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gemm_decode;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;               // 0..31
    const int warp = tid >> 5;               // 0..15
    const int s    = 2 * warp + (lane >> 4); // column slot 0..31 -> columns n0 + 8s .. +8
    const int g    = lane & 15;              // k group 0..15, all 16 groups inside this warp
    const int n0   = blockIdx.x * BN;        // first column of this block

    // chunk j covers rows [ASTEP*j, +ASTEP); group g takes the 16 consecutive rows ASTEP*j+16g
    const __half* bp = B + static_cast<std::size_t>(UNROLL * g) * N + (n0 + s * VEC);
    const std::size_t CHSTEP = static_cast<std::size_t>(ASTEP) * N;  // one chunk of k rows

    Acc8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int j = 0; j < NCHUNK; ++j) {
        int4 v[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)   // streaming: B is read once, never reused
            v[u] = __ldcs(reinterpret_cast<const int4*>(bp + static_cast<std::size_t>(u) * N));

        // A: 16 consecutive halves = 32 B, read-only path, L1 resident (only 16 KB total)
        const int arow = ASTEP * j + UNROLL * g;
        const int4 av0 = __ldg(reinterpret_cast<const int4*>(A + arow));      // halves 0..7
        const int4 av1 = __ldg(reinterpret_cast<const int4*>(A + arow + 8));  // halves 8..15

        __half2 ah[8];
        ah[0] = *reinterpret_cast<const __half2*>(&av0.x);
        ah[1] = *reinterpret_cast<const __half2*>(&av0.y);
        ah[2] = *reinterpret_cast<const __half2*>(&av0.z);
        ah[3] = *reinterpret_cast<const __half2*>(&av0.w);
        ah[4] = *reinterpret_cast<const __half2*>(&av1.x);
        ah[5] = *reinterpret_cast<const __half2*>(&av1.y);
        ah[6] = *reinterpret_cast<const __half2*>(&av1.z);
        ah[7] = *reinterpret_cast<const __half2*>(&av1.w);

#pragma unroll
        for (int t = 0; t < 8; ++t) {       // ah[t] = rows 2t and 2t+1 of this thread
            const float2 f = __half22float2(ah[t]);
            accum8(acc, f.x, v[2 * t]);
            accum8(acc, f.y, v[2 * t + 1]);
        }
        bp += CHSTEP;
    }

    // ---- epilogue: 16-lane butterfly, no barrier, no shared memory ----
    // width 16 keeps each half-warp independent: lane 0 sums slot 2*warp, lane 16 slot 2*warp+1
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        acc.a0 += __shfl_down_sync(0xffffffffu, acc.a0, off, 16);
        acc.a1 += __shfl_down_sync(0xffffffffu, acc.a1, off, 16);
        acc.a2 += __shfl_down_sync(0xffffffffu, acc.a2, off, 16);
        acc.a3 += __shfl_down_sync(0xffffffffu, acc.a3, off, 16);
        acc.a4 += __shfl_down_sync(0xffffffffu, acc.a4, off, 16);
        acc.a5 += __shfl_down_sync(0xffffffffu, acc.a5, off, 16);
        acc.a6 += __shfl_down_sync(0xffffffffu, acc.a6, off, 16);
        acc.a7 += __shfl_down_sync(0xffffffffu, acc.a7, off, 16);
    }

    if (g == 0) {                            // lanes 0 and 16 hold the final slot sums
        float* c = C + n0 + s * VEC;         // 32 B aligned
        __stcs(reinterpret_cast<float4*>(c),
               make_float4(acc.a0, acc.a1, acc.a2, acc.a3));
        __stcs(reinterpret_cast<float4*>(c + 4),
               make_float4(acc.a4, acc.a5, acc.a6, acc.a7));
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_decode;
    gemm_kernel<<<NB, THREADS, 0, stream>>>(A, B, C);
}
