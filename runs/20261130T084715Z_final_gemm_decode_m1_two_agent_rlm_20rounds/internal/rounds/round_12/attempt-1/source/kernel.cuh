
// Round 12 = round 10 (0.5305 ms, 96.7 % of peak DRAM read, 97.2 % DRAM active) with ONE idea:
// TWO BLOCKS PER SM, so that when one block enters its epilogue (barrier + shared reduce + C
// store, which issues no DRAM reads) the other resident block is still streaming B.  All 112
// blocks of round 10 finished at the same instant, so the global end-of-kernel epilogue was a
// DRAM bubble; with 224 blocks over 142 SMs the two blocks of an SM are independent and their
// epilogues overlap the partner's loads.
//
//   BN      = 128 columns/block (was 256)          NB = N/BN = 224 blocks (grid.x)
//   THREADS = 512, __launch_bounds__(512, 2)       -> 2 blocks/SM, <= 64 regs/thread
//   VEC     = 8, NSLOT = BN/VEC = 16 column slots  KGRP = THREADS/NSLOT = 32 k groups
//   UNROLL  = 8 consecutive k rows/thread/iter     ASTEP = KGRP*UNROLL = 256 rows/chunk
//   NCHUNK  = K/ASTEP = 32 chunks                  per-thread depth 8*32 = 256 k rows
//   Per-SM bytes in flight unchanged: 32 warps x 8 loads x 16 B = 128 KB (round 10: 16 x 16 x 16).
//
// Unchanged from round 10: __ldcs + int4 for every B load (one LDG.E.EF.128 per 16 B), __ldg +
// int4 for the warp-broadcast A vector (no A staging, no shared A, no prologue barrier),
// accum8 = __half22float2 + 8 FP32 fmaf, __stcs C store, __restrict__ pointers, no barrier in
// the k loop, and the zero-DRAM in-block split-K epilogue (now 32 x 128 FP32 = 16384 B = sA)
// with exactly ONE __syncthreads(), between the partial stores and the sum.
//
// Coverage is exact: 32 groups x 8 rows = 256 rows per chunk, 32 chunks = 8192 = K;
// 224 blocks x 128 columns = 28672 = N.  A + ASTEP*j + 8g is 16 B aligned and in range.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace gemm_decode {
constexpr int M = 1, N = 28672, K = 8192;   // the only shape this kernel must handle

constexpr int VEC     = 8;                   // halves per thread per k row -> one 16 B load
constexpr int BN      = 128;                 // contiguous columns owned by one block
constexpr int NB      = N / BN;              // 224 column blocks (grid.x)
constexpr int THREADS = 512;                 // 16 warps per block, 2 blocks per SM
constexpr int NSLOT   = BN / VEC;            // 16 column slots
constexpr int KGRP    = THREADS / NSLOT;     // 32 in-block split-K groups
constexpr int UNROLL  = 8;                   // consecutive k rows per iteration
constexpr int ASTEP   = KGRP * UNROLL;       // 256 k rows per chunk
constexpr int NCHUNK  = K / ASTEP;           // 32 chunks over K
constexpr int KC      = K / KGRP;            // 256 k rows per thread

static_assert(N % BN == 0, "N must tile exactly");
static_assert(NSLOT * VEC == BN, "one 16 B chunk per slot");
static_assert(NSLOT * KGRP == THREADS, "thread grid must tile");
static_assert(KGRP * UNROLL == ASTEP, "chunk = groups x rows");
static_assert(K % ASTEP == 0, "chunks must tile K");
static_assert(K % KGRP == 0, "K must split exactly");
static_assert(UNROLL * NCHUNK == KC, "k loop must be exact");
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

// One 16 B read-only A load covers this thread's UNROLL = 8 consecutive k rows; fold them into
// the 8 accumulators against the 8 prefetched B payloads.
__device__ __forceinline__ void consume(Acc8& acc, const int4& av, const int4 (&v)[gemm_decode::UNROLL]) {
    const __half2* ah = reinterpret_cast<const __half2*>(&av);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const float2 f = __half22float2(ah[t]);
        accum8(acc, f.x, v[2 * t]);
        accum8(acc, f.y, v[2 * t + 1]);
    }
}

// Writes its BN columns of C directly: in-block split-K reduction, no partials in DRAM.
__global__ void __launch_bounds__(gemm_decode::THREADS, 2)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gemm_decode;
    __shared__ __align__(16) __half sA[K];  // epilogue reduce buffer only (32 x 128 FP32)

    const int tid = threadIdx.x;
    const int s   = tid % NSLOT;         // column slot: columns n0 + s*8 .. +8
    const int g   = tid / NSLOT;         // k group 0..31
    const int n0  = blockIdx.x * BN;     // first column of this block

    // chunk j covers rows [ASTEP*j, +ASTEP); group g takes the 8 consecutive rows ASTEP*j+8g
    const __half* bp = B + static_cast<std::size_t>(UNROLL * g) * N + (n0 + s * VEC);
    const std::size_t CHSTEP = static_cast<std::size_t>(ASTEP) * N;  // one chunk of k rows

    // ---- no A staging, no barrier: the first 16 B B-loads are the first instructions ----
    int4 v0[UNROLL];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u)   // streaming: B is read once, never reused
        v0[u] = __ldcs(reinterpret_cast<const int4*>(bp + static_cast<std::size_t>(u) * N));

    Acc8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    {   // chunk j = 0 with the prefetched payload; A read from L1 after the LDGs are in flight
        const int4 av = __ldg(reinterpret_cast<const int4*>(A + UNROLL * g));
        consume(acc, av, v0);
    }
    bp += CHSTEP;

    for (int j = 1; j < NCHUNK; ++j) {
        int4 v[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)
            v[u] = __ldcs(reinterpret_cast<const int4*>(bp + static_cast<std::size_t>(u) * N));
        const int4 av = __ldg(reinterpret_cast<const int4*>(A + ASTEP * j + UNROLL * g));
        consume(acc, av, v);
        bp += CHSTEP;
    }

    // ---- zero-DRAM epilogue: sA is untouched until here, now it is KGRP x BN FP32 partials ----
    float* red  = reinterpret_cast<float*>(sA);
    float* mine = red + g * BN + s * VEC;   // 32 B aligned: no slot is written twice
    *reinterpret_cast<float4*>(mine)     = make_float4(acc.a0, acc.a1, acc.a2, acc.a3);
    *reinterpret_cast<float4*>(mine + 4) = make_float4(acc.a4, acc.a5, acc.a6, acc.a7);
    __syncthreads();                        // the ONLY barrier in the kernel

    if (tid < BN) {                         // 128 threads
        float sum = 0.f;
#pragma unroll
        for (int q = 0; q < KGRP; ++q) sum += red[q * BN + tid];  // stride 128 floats, conflict free
        __stcs(&C[n0 + tid], sum);   // write-streaming: C is never re-read by this kernel
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_decode;
    gemm_kernel<<<NB, THREADS, 0, stream>>>(A, B, C);
}
