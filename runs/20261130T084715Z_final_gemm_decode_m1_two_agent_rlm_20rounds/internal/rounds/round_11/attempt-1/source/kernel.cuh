// Round 11 = round 10 with a NEW DECOMPOSITION whose only goal is DRAM PAGE LOCALITY.
//
// Round 10 was at 96.7 % of peak-sustained read with only 2.76 % of DRAM cycles idle, and
// rounds 7/8/9 proved every supply-side knob (instruction count, warps, pipelining) irrelevant.
// The one untested hypothesis is page locality: round 10 gave each block BN = 256 columns, so
// a block read only 512 B of a k row and then jumped 57,344 B.  With 112 blocks x 256 rows in
// flight the memory controller juggled 28,672 separate 512 B segments.
//
// Now each block owns BN = 1024 columns => 2 KB of every k row, 4x longer runs and 4x fewer
// concurrent segments.  The 4x wider tile is paid for with a cross-block split-K of 4, so the
// grid is still 28 x 4 = 112 blocks = one block per SM (perfectly balanced, one wave), and the
// only added cost is one tiny FP32 reduce kernel plus 448 KiB of L2-resident partial traffic.
//
//  * BN = 1024, NB = 28, KSPL = 4, grid dim3(28, 4), THREADS = 512, VEC = 8.
//    NSLOT = BN / VEC = 128 (4 warps = one whole k row = one contiguous 2 KB run per block),
//    KGRP = THREADS / NSLOT = 4, KC = K / KSPL = 2048 rows per block,
//    UNROLL = 16, ASTEP = KGRP * UNROLL = 64 rows per chunk, NCHUNK = KC / ASTEP = 32.
//  * B: 16 x __ldcs int4 (LDG.E.EF.128), one per 16 B, evict-first because B is read once.
//  * A: 2 x __ldg int4 per iteration (32 B, warp-broadcast, L1 resident) -- no shared staging,
//    so there is NO __syncthreads() anywhere in this kernel.
//  * Epilogue: two float4 stores of the 8 accumulators into a split-K partial buffer.
//  * reduce_kernel<<<28, 256>>> then sums the 4 partials per column and __stcs them to C.
//
// Coverage is exact: 4 groups x 16 rows = 64 rows per chunk x 32 chunks = 2048 = KC, and
// 4 k splits x 2048 = 8192 = K.  No tails, no masks, no value-dependent branching.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace gemm_decode {
constexpr int M = 1, N = 28672, K = 8192;   // the only shape this kernel must handle

constexpr int VEC     = 8;                   // halves per thread per k row -> one 16 B load
constexpr int BN      = 1024;                // contiguous columns per block -> 2 KB DRAM runs
constexpr int NB      = N / BN;              // 28 column tiles (grid.x)
constexpr int KSPL    = 4;                   // cross-block split-K (grid.y)
constexpr int THREADS = 512;                 // 16 warps; one block per SM
constexpr int NSLOT   = BN / VEC;            // 128 column slots == 4 warps per k row
constexpr int KGRP    = THREADS / NSLOT;     // 4 in-block k groups
constexpr int KC      = K / KSPL;            // 2048 k rows per block
constexpr int UNROLL  = 16;                  // consecutive k rows per thread per iteration
constexpr int ASTEP   = KGRP * UNROLL;       // 64 k rows per chunk
constexpr int NCHUNK  = KC / ASTEP;          // 32 chunks over the block's k range
constexpr int RED_T   = 256;                 // reduce_kernel block size
constexpr int RED_B   = N / (RED_T * 4);     // 28 blocks x 256 threads x float4 == N

static_assert(N % BN == 0, "N must tile exactly");
static_assert(NSLOT * VEC == BN, "one 16 B chunk per slot");
static_assert(NSLOT * KGRP == THREADS, "thread grid must tile");
static_assert(NSLOT % 32 == 0, "a warp must never span two k rows");
static_assert(KGRP * UNROLL == ASTEP, "chunk = groups x rows");
static_assert(KC % ASTEP == 0, "chunks must tile KC");
static_assert(K % KSPL == 0, "K must split exactly");
static_assert(KSPL * KC == K, "k splits cover K");
static_assert(ASTEP * (NCHUNK - 1) + UNROLL * (KGRP - 1) + UNROLL == KC, "A rows in range");
static_assert(RED_B * RED_T * 4 == N, "reduce grid must cover N exactly");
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

// Two 16 B read-only global loads fetch the 16 consecutive A values this iteration needs.
// The 128 threads of a k group share the address, so each LDG is a warp broadcast L1 hit.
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

// Main kernel: writes its 8 accumulators per thread to the split-K partial buffer P.
// No shared memory at all, therefore no barrier at all.
__global__ void __launch_bounds__(gemm_decode::THREADS)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ P) {
    using namespace gemm_decode;
    const int tid = threadIdx.x;
    const int s   = tid % NSLOT;         // column slot: columns n0 + s*8 .. +8
    const int g   = tid / NSLOT;         // k group (0..3)
    const int n0  = blockIdx.x * BN;     // first column of this block
    const int kb  = blockIdx.y * KC;     // first k row of this block

    // chunk j covers rows [kb + ASTEP*j, +ASTEP); group g takes rows kb+ASTEP*j+16g .. +16
    const __half* bp = B + static_cast<std::size_t>(kb + UNROLL * g) * N + (n0 + s * VEC);
    const std::size_t CHSTEP = static_cast<std::size_t>(ASTEP) * N;  // one chunk of k rows

    // ---- the first 16 B loads are the first instructions: DRAM busy from cycle 0 ----
    int4 v0[UNROLL];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u)   // streaming: B is read once, never reused
        v0[u] = __ldcs(reinterpret_cast<const int4*>(bp + static_cast<std::size_t>(u) * N));

    Acc8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    {   // chunk j = 0 with the prefetched payload; A is an L1 hit after the LDGs are in flight
        __half2 ah[8];
        load_a16(ah, A + kb + UNROLL * g);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float2 f = __half22float2(ah[t]);
            accum8(acc, f.x, v0[2 * t]);
            accum8(acc, f.y, v0[2 * t + 1]);
        }
    }
    bp += CHSTEP;

    for (int j = 1; j < NCHUNK; ++j) {
        int4 v[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)
            v[u] = __ldcs(reinterpret_cast<const int4*>(bp + static_cast<std::size_t>(u) * N));
        __half2 ah[8];
        load_a16(ah, A + kb + ASTEP * j + UNROLL * g);   // 32 B aligned, warp-broadcast
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float2 f = __half22float2(ah[t]);
            accum8(acc, f.x, v[2 * t]);
            accum8(acc, f.y, v[2 * t + 1]);
        }
        bp += CHSTEP;
    }

    // ---- epilogue: 8 FP32 accumulators -> two float4 stores into the split-K buffer ----
    float* mine = P + static_cast<std::size_t>(blockIdx.y) * N + (n0 + s * VEC);
    *reinterpret_cast<float4*>(mine)     = make_float4(acc.a0, acc.a1, acc.a2, acc.a3);
    *reinterpret_cast<float4*>(mine + 4) = make_float4(acc.a4, acc.a5, acc.a6, acc.a7);
}

// Tiny FP32 reduce: one float4 of C per thread, KSPL partials summed in fixed order.
__global__ void __launch_bounds__(gemm_decode::RED_T)
reduce_kernel(const float* __restrict__ P, float* __restrict__ C) {
    using namespace gemm_decode;
    const int idx = (blockIdx.x * RED_T + threadIdx.x) * 4;   // 0 .. N-4, multiple of 4
    float4 sum = *reinterpret_cast<const float4*>(P + idx);
#pragma unroll
    for (int q = 1; q < KSPL; ++q) {
        const float4 t = __ldcs(reinterpret_cast<const float4*>(
            P + static_cast<std::size_t>(q) * N + idx));
        sum.x += t.x;
        sum.y += t.y;
        sum.z += t.z;
        sum.w += t.w;
    }
    __stcs(reinterpret_cast<float4*>(C + idx), sum);   // C written once, never re-read
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_decode;
    // split-K partial buffer: allocation only, no cached data, never freed.
    static float* gP = nullptr;
    if (gP == nullptr) {
        cudaMalloc(reinterpret_cast<void**>(&gP),
                   static_cast<std::size_t>(KSPL) * N * sizeof(float));   // 448 KiB
    }
    gemm_kernel<<<dim3(NB, KSPL), THREADS, 0, stream>>>(A, B, gP);
    reduce_kernel<<<RED_B, RED_T, 0, stream>>>(gP, C);
}
