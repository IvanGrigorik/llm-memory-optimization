// Round 14 = round 10 (0.5305 ms, 881 GB/s, dram read 96.71 % of peak, dram active 97.24 %,
// 40 regs/thread, no spill) with the requested in-flight depth actually reachable:
//
//  * UNROLL 16 -> 32 (ASTEP = KGRP*UNROLL = 512 rows per chunk, NCHUNK = 16), so one iteration
//    of the k loop issues 32 independent 16 B __ldcs B loads before the first accum8.
//    Round 10 asked for 16 but ptxas held only ~5-6 of them live (40 regs), so the intended
//    memory-level parallelism was never realised.
//  * __launch_bounds__(THREADS, 1): with one block per SM (112 blocks, 142 SMs) ptxas may use
//    up to 128 registers instead of the 3-blocks/SM budget it assumed before, so it can keep a
//    much larger part of the payload live.
//  * A for one iteration is now 32 consecutive halves (64 B) fetched by four 16 B __ldg loads
//    (LDG.E.CONSTANT.128, warp broadcast since g = warp id, L1 resident, no staging, no
//    prologue barrier).
//
// Everything else is byte-identical to round 10: BN = 256, NB = 112 blocks (one balanced wave),
// THREADS = 512, VEC = 8, NSLOT = 32 (s = tid%32, g = tid/32 = warp id, so every warp load is
// ONE contiguous 512 B run of ONE k row), KGRP = 16, KC = 512 k rows per thread, __ldcs int4
// for B, accum8 = __half22float2 + 8 FP32 fmaf, __stcs for C, no barrier inside the k loop,
// single kernel, no atomics/partials in DRAM, and the same zero-DRAM in-block split-K epilogue
// (sA reused as 16 x 256 FP32 partials, one __syncthreads() after the fill, one before the
// reduce, 256 threads sum 16 values and stream C out).
//
// Coverage is exact: 16 groups x 32 rows = 512 rows per chunk, 16 chunks = 8192 = K; 112 blocks
// x 256 columns = 28672 = N. arow = 512j + 32g is a multiple of 32 halves = 64 B, so all four A
// loads are 16 B aligned and stay inside the 8192-half A row. No tails, no masks.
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
constexpr int UNROLL  = 32;                  // consecutive k rows per iteration (in flight)
constexpr int ASTEP   = KGRP * UNROLL;       // 512 k rows per chunk
constexpr int NCHUNK  = K / ASTEP;           // 16 chunks over K

static_assert(N % BN == 0, "N must tile exactly");
static_assert(NSLOT * VEC == BN, "one 16 B chunk per slot");
static_assert(NSLOT * KGRP == THREADS, "thread grid must tile");
static_assert(NSLOT == 32, "one warp must cover exactly one k row (512 B run)");
static_assert(KGRP * UNROLL == ASTEP, "chunk = groups x rows");
static_assert(K % ASTEP == 0, "chunks must tile K");
static_assert(K % KGRP == 0, "K must split exactly");
static_assert(KC == NCHUNK * UNROLL, "k loop must be exact");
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

// Scatter one 16 B (8 halves = 4 half2) payload into the A register array at half2 slot off.
__device__ __forceinline__ void unpack4(__half2 (&ah)[16], int off, const int4& r) {
    ah[off + 0] = *reinterpret_cast<const __half2*>(&r.x);
    ah[off + 1] = *reinterpret_cast<const __half2*>(&r.y);
    ah[off + 2] = *reinterpret_cast<const __half2*>(&r.z);
    ah[off + 3] = *reinterpret_cast<const __half2*>(&r.w);
}

// Writes its 256 columns of C directly: in-block split-K reduction, no partials in DRAM.
__global__ void __launch_bounds__(gemm_decode::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gemm_decode;
    __shared__ __align__(16) __half sA[K];  // epilogue reduce buffer only (16 x 256 FP32)

    const int tid = threadIdx.x;
    const int s   = tid % NSLOT;         // column slot: columns n0 + s*8 .. +8
    const int g   = tid / NSLOT;         // k group == warp id
    const int n0  = blockIdx.x * BN;     // first column of this block

    // chunk j covers rows [ASTEP*j, +ASTEP); group g takes the 32 consecutive rows ASTEP*j+32g
    const __half* bp = B + static_cast<std::size_t>(UNROLL * g) * N + (n0 + s * VEC);
    const std::size_t CHSTEP = static_cast<std::size_t>(ASTEP) * N;  // one chunk of k rows

    Acc8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // ---- no A staging, no barrier: the 32 B loads are the first instructions ----
    int4 v0[UNROLL];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u)   // streaming: B is read once, never reused
        v0[u] = __ldcs(reinterpret_cast<const int4*>(bp + static_cast<std::size_t>(u) * N));

    {   // chunk j = 0 with the prefetched payload; A read from L1 after the LDGs are in flight
        const int arow = UNROLL * g;                       // 32 consecutive halves
        const int4 a0 = __ldg(reinterpret_cast<const int4*>(A + arow));
        const int4 a1 = __ldg(reinterpret_cast<const int4*>(A + arow + 8));
        const int4 a2 = __ldg(reinterpret_cast<const int4*>(A + arow + 16));
        const int4 a3 = __ldg(reinterpret_cast<const int4*>(A + arow + 24));
        __half2 ah[16];
        unpack4(ah, 0, a0);
        unpack4(ah, 4, a1);
        unpack4(ah, 8, a2);
        unpack4(ah, 12, a3);
#pragma unroll
        for (int t = 0; t < 16; ++t) {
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
        const int arow = ASTEP * j + UNROLL * g;           // 64 B aligned, warp-broadcast L1 hit
        const int4 a0 = __ldg(reinterpret_cast<const int4*>(A + arow));
        const int4 a1 = __ldg(reinterpret_cast<const int4*>(A + arow + 8));
        const int4 a2 = __ldg(reinterpret_cast<const int4*>(A + arow + 16));
        const int4 a3 = __ldg(reinterpret_cast<const int4*>(A + arow + 24));
        __half2 ah[16];
        unpack4(ah, 0, a0);
        unpack4(ah, 4, a1);
        unpack4(ah, 8, a2);
        unpack4(ah, 12, a3);
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const float2 f = __half22float2(ah[t]);
            accum8(acc, f.x, v[2 * t]);
            accum8(acc, f.y, v[2 * t + 1]);
        }
        bp += CHSTEP;
    }

    // ---- zero-DRAM epilogue: sA is untouched until here, now it is KGRP x BN FP32 partials ----
    __syncthreads();
    float* red  = reinterpret_cast<float*>(sA);
    float* mine = red + g * BN + s * VEC;   // 32 B aligned: no slot is written twice
    *reinterpret_cast<float4*>(mine)     = make_float4(acc.a0, acc.a1, acc.a2, acc.a3);
    *reinterpret_cast<float4*>(mine + 4) = make_float4(acc.a4, acc.a5, acc.a6, acc.a7);
    __syncthreads();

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
