// Round 19 = round 18 (0.5304 ms, 881 GB/s = 96.6 % of the ncu peak-sustained read rate,
// ideal traffic, ideal sectors, ONE barrier) with ONE latency change: the 32 B A vector is
// prefetched one chunk ahead into a second register set, so the L1-hit A load of chunk j+1 is
// issued while chunk j's 16 streaming B loads are still in flight and is already resident when
// chunk j+1 is consumed.  The A load used to sit at the HEAD of every iteration's dependency
// chain (load -> __half22float2 -> 8 fmaf) for all 16 warps of the block, with only 16 warps/SM
// to hide it.
//
// REPAIR: the first attempt primed ahA with chunk 0 only and then started the loop at j = 1,
// which consumed chunk 0's A for chunk 1 (off-by-one, wrong results).  The prologue now also
// loads chunk 1's A into ahB and copies it into ahA, so on entry to iteration j ahA holds
// exactly chunk j's A (induction: prefetch fills ahB with chunk j+1, then it is copied).
//
// Two-stage A pipeline: ahA holds the A values of the chunk being consumed, ahB receives the
// next chunk's values; at the end of the body ahB is copied into ahA (8 register moves, no
// memory traffic).  The A index for chunk j is j * ASTEP + UNROLL * g, and the prefetch reads
// ((j+1) & (NCHUNK-1)) so the last iteration re-reads chunk 0's A (in bounds, discarded) and no
// branch or tail code is needed.
//
// Everything else is byte-identical to round 18: BN = 256, NB = 112 blocks (one balanced wave,
// one block/SM), THREADS = 512, VEC = 8, NSLOT = 32 (s = tid%32, g = tid/32 = warp id, so a warp
// load is one contiguous 512 B run of one k row), KGRP = 16, KC = 512, UNROLL = 16 consecutive
// k rows per thread per iteration, ASTEP = 256 rows/chunk, NCHUNK = 32 chunks, int4 __ldlu
// (last-use) B loads first in every iteration, __ldg A broadcast from L1 (no staging, no prologue
// barrier), accum8 = __half22float2 + 8 FP32 fmaf, __stcs C stores, no barrier in the k loop, and
// the zero-DRAM in-block split-K epilogue that reuses sA as a 16 x 256 FP32 partial buffer.
// ONE __syncthreads in the whole kernel.
//
// Coverage is exact: 16 groups x 16 rows = 256 rows per chunk, 32 chunks = 8192 = K; every thread
// covers 512 k rows and every chunk is multiplied by its own A values.  No tails, no masks.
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
constexpr int NSLOT   = BN / VEC;            // 32 column slots == one full warp
constexpr int KGRP    = THREADS / NSLOT;     // 16 in-block split-K groups == warp id
constexpr int KC      = K / KGRP;            // 512 k rows per thread
constexpr int UNROLL  = 16;                  // consecutive k rows per iteration
constexpr int ASTEP   = KGRP * UNROLL;       // 256 k rows per chunk
constexpr int NCHUNK  = K / ASTEP;           // 32 chunks over K

static_assert(N % BN == 0, "N must tile exactly");
static_assert(NSLOT * VEC == BN, "one 16 B chunk per slot");
static_assert(NSLOT * KGRP == THREADS, "thread grid must tile");
static_assert(NSLOT == 32, "one warp must cover exactly one k row (512 B run)");
static_assert(K % KGRP == 0, "K must split exactly");
static_assert(K % ASTEP == 0, "chunks must tile K");
static_assert(ASTEP == KGRP * UNROLL, "chunk = groups x rows");
static_assert(KC == NCHUNK * UNROLL, "k loop must be exact");
static_assert((NCHUNK & (NCHUNK - 1)) == 0, "chunk wrap for the A prefetch needs a power of 2");
static_assert(ASTEP * (NCHUNK - 1) + UNROLL * (KGRP - 1) + UNROLL == K, "A rows in range");
static_assert(KGRP * BN * (int)sizeof(float) <= K * (int)sizeof(__half),
              "reduce buffer must fit in sA");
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

// Two 16 B read-only global loads fetch the 16 consecutive A values one chunk needs.
// Whole warp shares the same address (g = warp id), so each LDG is a warp broadcast L1 hit.
__device__ __forceinline__ void load_a16(__half2 (&ah)[8], const __half* __restrict__ p) {
    const int4 lo = __ldg(reinterpret_cast<const int4*>(p));      // halves 0..7
    const int4 hi = __ldg(reinterpret_cast<const int4*>(p + 8));  // halves 8..15
    ah[0] = *reinterpret_cast<const __half2*>(&lo.x);
    ah[1] = *reinterpret_cast<const __half2*>(&lo.y);
    ah[2] = *reinterpret_cast<const __half2*>(&lo.z);
    ah[3] = *reinterpret_cast<const __half2*>(&lo.w);
    ah[4] = *reinterpret_cast<const __half2*>(&hi.x);
    ah[5] = *reinterpret_cast<const __half2*>(&hi.y);
    ah[6] = *reinterpret_cast<const __half2*>(&hi.z);
    ah[7] = *reinterpret_cast<const __half2*>(&hi.w);
}

// Writes its 256 columns of C directly: in-block split-K reduction, no partials in DRAM.
__global__ void __launch_bounds__(gemm_decode::THREADS)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gemm_decode;
    __shared__ __align__(16) __half sA[K];  // epilogue reduce buffer only (16 x 256 FP32)

    const int tid = threadIdx.x;
    const int s   = tid % NSLOT;         // column slot: columns n0 + s*8 .. +8
    const int g   = tid / NSLOT;         // k group == warp id
    const int n0  = blockIdx.x * BN;     // first column of this block

    // chunk j covers rows [ASTEP*j, +ASTEP); group g takes the 16 consecutive rows ASTEP*j+16g
    const __half* bp = B + static_cast<std::size_t>(UNROLL * g) * N + (n0 + s * VEC);
    const std::size_t CHSTEP = static_cast<std::size_t>(ASTEP) * N;  // one chunk of k rows

    Acc8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // ---- chunk j = 0: streaming B loads are the first instructions, then its A vector ----
    int4 v0[UNROLL];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u)   // last-use (LDG.E.LU.128): drop the line on use
        v0[u] = __ldlu(reinterpret_cast<const int4*>(bp + static_cast<std::size_t>(u) * N));

    __half2 ahA[8], ahB[8];
    load_a16(ahA, A + 0 * ASTEP + UNROLL * g);   // A of chunk 0 (consumed below)
    load_a16(ahB, A + 1 * ASTEP + UNROLL * g);   // A of chunk 1: also in flight already

#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const float2 f = __half22float2(ahA[t]);
        accum8(acc, f.x, v0[2 * t]);
        accum8(acc, f.y, v0[2 * t + 1]);
    }
    bp += CHSTEP;
#pragma unroll
    for (int t = 0; t < 8; ++t) ahA[t] = ahB[t];   // ahA now holds chunk 1

    for (int j = 1; j < NCHUNK; ++j) {   // chunk j is consumed with ahA
        int4 v[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)   // streaming: B is read once, never reused
            v[u] = __ldlu(reinterpret_cast<const int4*>(bp + static_cast<std::size_t>(u) * N));

        // prefetch the NEXT chunk's A while this chunk's B loads are still in flight.
        // ((j+1) & (NCHUNK-1)) wraps to chunk 0 on the last iteration: in bounds, discarded,
        // so the hot loop needs no branch and no tail code.
        load_a16(ahB, A + ASTEP * ((j + 1) & (NCHUNK - 1)) + UNROLL * g);

        // consume chunk j with ahA (already resident: no load on the dependency chain)
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float2 f = __half22float2(ahA[t]);
            accum8(acc, f.x, v[2 * t]);
            accum8(acc, f.y, v[2 * t + 1]);
        }
        bp += CHSTEP;
#pragma unroll
        for (int t = 0; t < 8; ++t) ahA[t] = ahB[t];   // register copy, no memory traffic
    }

    // ---- epilogue: no barrier here, sA is untouched until this point ----
    // Each warp stores its KGRP partials for its slot as soon as it leaves the k loop, so a
    // fast warp does not wait for the block's slowest warp before publishing its partials.
    float* red  = reinterpret_cast<float*>(sA);
    float* mine = red + g * BN + s * VEC;   // 32 B aligned: no slot is written twice
    *reinterpret_cast<float4*>(mine)     = make_float4(acc.a0, acc.a1, acc.a2, acc.a3);
    *reinterpret_cast<float4*>(mine + 4) = make_float4(acc.a4, acc.a5, acc.a6, acc.a7);

    __syncthreads();   // the ONLY barrier in the kernel: all partials visible before the sum

    if (tid < BN) {
        float sum = 0.f;
#pragma unroll
        for (int q = 0; q < KGRP; ++q) sum += red[q * BN + tid];  // conflict free, stride 256
        __stcs(&C[n0 + tid], sum);   // write-streaming: C is never re-read by this kernel
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_decode;
    gemm_kernel<<<NB, THREADS, 0, stream>>>(A, B, C);
}
