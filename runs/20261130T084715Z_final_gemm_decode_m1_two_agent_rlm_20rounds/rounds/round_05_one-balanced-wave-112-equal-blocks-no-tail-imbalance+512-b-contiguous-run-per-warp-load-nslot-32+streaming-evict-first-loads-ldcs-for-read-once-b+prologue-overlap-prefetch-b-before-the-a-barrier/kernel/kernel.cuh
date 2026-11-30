// Round 5: round 4 (0.5315 ms, 96.3 % of DRAM peak) + a different work decomposition.
// C[1,N] = A[1,K] * B[K,N], N = 28672, K = 8192, A/B FP16, C FP32 (single shape).
//
// What changed vs round 4 (load path, math and epilogue scheme kept identical):
//  * ONE BALANCED WAVE: BN = 256 columns/block => NB = 112 blocks, grid = 112 (1-D), so
//    every SM that gets work gets exactly one block and all blocks do identical work
//    (round 4: 224 blocks over 142 SMs = 82 SMs with 2 blocks, 60 with 1 => ~42 % of the
//    SMs idle for the last ~45 % of the kernel).
//  * 512 B CONTIGUOUS WARP RUNS: NSLOT = BN/VEC = 32 column slots, so s = tid % 32 and
//    g = tid / 32 = warp id: warp w is exactly k group w and covers all 256 columns of one
//    k row, i.e. each warp load instruction is one contiguous 512 B run of a single k row
//    (round 4: 16 slots => two separate 256 B runs in two different k rows).
//  * KGRP = THREADS/NSLOT = 16, KC = K/KGRP = 512 k rows per thread, UNROLL = 8 => 64
//    exact iterations.  __launch_bounds__(512) with no min-blocks: only 112 blocks exist,
//    so one block per SM and ptxas may use up to 128 registers.
//  * Prologue overlap kept: first UNROLL __ldcs loads issued before the A staging copy.
//  * Epilogue scheme unchanged, sized for KGRP = 16 / BN = 256: sA (16384 B) is reused as a
//    16 x 256 FP32 partial buffer (16384 B, exactly its size), then 256 threads sum the 16
//    partials and write C coalesced.  Zero DRAM partials, one kernel, one wave.
//
// Everything divides exactly: 112*256 = 28672, 16*512 = 8192, 512/8 = 64, 256 = 32*8,
// 512*8*2 = 8192.  No tails, no masks.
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
constexpr int UNROLL  = 8;                   // independent 16 B loads in flight per thread
constexpr int APASS   = K / (THREADS * VEC); // 2 passes to stage the whole A row

static_assert(N % BN == 0, "N must tile exactly");
static_assert(NSLOT * VEC == BN, "one 16 B chunk per slot");
static_assert(NSLOT * KGRP == THREADS, "thread grid must tile");
static_assert(NSLOT == 32, "one warp must cover exactly one k row (512 B run)");
static_assert(K % KGRP == 0, "K must split exactly");
static_assert(KC % UNROLL == 0, "k loop must be exact");
static_assert(THREADS * VEC * APASS == K, "A staging must cover A exactly");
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

// Writes its 256 columns of C directly: in-block split-K reduction, no partials in DRAM.
__global__ void __launch_bounds__(gemm_decode::THREADS)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gemm_decode;
    __shared__ __align__(16) __half sA[K];  // whole A row, 16 KB; later reused as reduce buffer

    const int tid = threadIdx.x;
    const int s   = tid % NSLOT;         // column slot: columns n0 + s*8 .. +8
    const int g   = tid / NSLOT;         // k group == warp id: k rows g, g+16, g+32, ...
    const int n0  = blockIdx.x * BN;     // first column of this block

    const std::size_t KSTEP = static_cast<std::size_t>(KGRP) * N;   // 16 k rows apart
    const __half* bp = B + static_cast<std::size_t>(g) * N + (n0 + s * VEC);

    // ---- prologue overlap: first UNROLL B loads in flight before staging A ----
    int4 v0[UNROLL];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u)   // streaming: B is read once, never reused
        v0[u] = __ldcs(reinterpret_cast<const int4*>(bp + static_cast<std::size_t>(u) * KSTEP));

    // Stage A once (2 passes of 512 threads x 16 B); A is L2-resident across the 112 blocks.
#pragma unroll
    for (int p = 0; p < APASS; ++p) {
        const int e = (p * THREADS + tid) * VEC;
        *reinterpret_cast<int4*>(&sA[e]) = *reinterpret_cast<const int4*>(A + e);
    }
    __syncthreads();

    Acc8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll
    for (int u = 0; u < UNROLL; ++u)
        accum8(acc, __half2float(sA[g + KGRP * u]), v0[u]);
    bp += static_cast<std::size_t>(UNROLL) * KSTEP;
    int ai = g + KGRP * UNROLL;                                      // sA index of next load

    for (int i = UNROLL; i < KC; i += UNROLL) {
        int4 v[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)
            v[u] = __ldcs(reinterpret_cast<const int4*>(bp + static_cast<std::size_t>(u) * KSTEP));
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)
            accum8(acc, __half2float(sA[ai + KGRP * u]), v[u]);
        bp += static_cast<std::size_t>(UNROLL) * KSTEP;
        ai += KGRP * UNROLL;
    }

    // ---- zero-DRAM epilogue: sA is dead, reuse it as KGRP x BN FP32 partials ----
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
        C[n0 + tid] = sum;
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_decode;
    gemm_kernel<<<NB, THREADS, 0, stream>>>(A, B, C);
}
