// Round 8 = round 7 (0.5313 ms, 880 GB/s, DRAM read 96.6 % of peak, DRAM active 97.1 %)
// with ONE change: 1024-thread block (32 warps/SM) at the SAME in-flight byte depth.
// Round 7 showed instruction pressure is not the limit (mio_throttle 38.3 -> 20.0,
// short_scoreboard 17.8 -> 9.9, time unchanged, long_scoreboard 67.2 -> 88.0), so the
// kernel is DRAM-bound at only 16 warps/SM.  Doubling the warps while keeping
// warps*loads_in_flight constant (32 warps x 8 loads = 16 warps x 16 loads = 128 KB/SM)
// gives twice as many warps to absorb residual latency jitter.
//
// Decomposition (rescaled from round 7, only the block shape changes):
//   THREADS = 1024, BN = 256, NB = N/BN = 112 blocks (one per SM), VEC = 8,
//   NSLOT = BN/VEC = 32, KGRP = THREADS/NSLOT = 32, KC = K/KGRP = 256 k rows per thread,
//   UNROLL = 8 consecutive k rows per iteration, ASTEP = KGRP*UNROLL = 256 rows per chunk,
//   NCHUNK = K/ASTEP = 32 exact iterations, APASS = K/(THREADS*VEC) = 1.
//   group g of chunk j owns rows [256*j + 8*g, +8) => the A values of one iteration are a
//   single 16 B vector, fetched by ONE LDS.128 (arow is a multiple of 8).
//   Coverage exact: 32 groups x 8 rows = 256 rows/chunk x 32 chunks = 8192 = K.
// A warp is still one k group x 32 slots = one contiguous 512 B run per B load instruction.
//
// Epilogue: KGRP = 32 partials x 256 columns = 32 KB no longer fits in the 16 KB sA, so the
// in-block split-K fold runs in two phases (deterministic, no atomics, no DRAM partials):
// warps 0..15 stage their 8 accumulators, warps 16..31 add theirs into that half, then 256
// threads sum the 16 rows.  All three barriers sit outside the k loop.
//
// Unchanged from round 7: __ldcs (streaming, evict-first) int4 B loads -- B is read once;
// int4 A staging copy; accum8 = __half22float2 + 8 FP32 fmaf; single 16 KB __shared__ sA
// staged once per block; no __syncthreads() in the k loop; prologue prefetch of the first
// UNROLL B loads issued before the A staging copy and its barrier.
//
// Register budget: UNROLL = 8 int4 payload = 32 regs + 4 (A vector) + 8 accumulators +
// pointers/counters.  __launch_bounds__(1024, 1) caps ptxas at 64 regs (1024 x 64 = 65536).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace gemm_decode {
constexpr int M = 1, N = 28672, K = 8192;    // the only shape this kernel must handle

constexpr int VEC     = 8;                    // halves per thread per k row -> one 16 B load
constexpr int BN      = 256;                  // contiguous columns owned by one block
constexpr int NB      = N / BN;               // 112 column blocks (grid.x) = one balanced wave
constexpr int THREADS = 1024;                 // 32 warps; one block per SM
constexpr int NSLOT   = BN / VEC;             // 32 column slots == one full warp
constexpr int KGRP    = THREADS / NSLOT;      // 32 in-block split-K groups == warp id
constexpr int KC      = K / KGRP;             // 256 k rows per thread
constexpr int UNROLL  = 8;                    // consecutive k rows per iteration (8 loads in flight)
constexpr int ASTEP   = KGRP * UNROLL;        // 256 k rows per chunk
constexpr int NCHUNK  = K / ASTEP;            // 32 chunks over K
constexpr int APASS   = K / (THREADS * VEC);  // 1 pass to stage the whole A row
constexpr int REDROW  = KGRP / 2;             // 16 partial rows per reduction phase

static_assert(N % BN == 0, "N must tile exactly");
static_assert(NSLOT * VEC == BN, "one 16 B chunk per slot");
static_assert(NSLOT * KGRP == THREADS, "thread grid must tile");
static_assert(NSLOT == 32, "one warp must cover exactly one k row (512 B run)");
static_assert(KGRP * UNROLL == ASTEP, "chunk = groups x rows");
static_assert(K % ASTEP == 0, "chunks must tile K");
static_assert(KC % UNROLL == 0, "k loop must be exact");
static_assert(THREADS * VEC * APASS == K, "A staging must cover A exactly");
static_assert(REDROW * BN * (int)sizeof(float) <= K * (int)sizeof(__half),
              "two-phase reduce buffer must fit in sA");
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

// One 16 B shared-memory load fetches the 8 consecutive A values this iteration needs.
__device__ __forceinline__ void load_a8(__half2 (&ah)[4], const __half* p) {
    const int4 lo = *reinterpret_cast<const int4*>(p);      // halves 0..7, 16 B aligned
    ah[0] = *reinterpret_cast<const __half2*>(&lo.x);
    ah[1] = *reinterpret_cast<const __half2*>(&lo.y);
    ah[2] = *reinterpret_cast<const __half2*>(&lo.z);
    ah[3] = *reinterpret_cast<const __half2*>(&lo.w);
}

// Writes its 256 columns of C directly: in-block split-K reduction, no partials in DRAM.
__global__ void __launch_bounds__(gemm_decode::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gemm_decode;
    __shared__ __align__(16) __half sA[K];  // whole A row, 16 KB; later reused as reduce buffer

    const int tid = threadIdx.x;
    const int s   = tid % NSLOT;         // column slot: columns n0 + s*8 .. +8
    const int g   = tid / NSLOT;         // k group == warp id (0..31)
    const int n0  = blockIdx.x * BN;     // first column of this block

    // chunk j covers rows [ASTEP*j, +ASTEP); group g takes the 8 consecutive rows ASTEP*j+8g
    const __half* bp = B + static_cast<std::size_t>(UNROLL * g) * N + (n0 + s * VEC);
    const std::size_t CHSTEP = static_cast<std::size_t>(ASTEP) * N;  // one chunk of k rows

    // ---- prologue overlap: first UNROLL B loads in flight before staging A ----
    int4 v0[UNROLL];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u)   // streaming: B is read once, never reused
        v0[u] = __ldcs(reinterpret_cast<const int4*>(bp + static_cast<std::size_t>(u) * N));

    // Stage A once (1 pass of 1024 threads x 16 B); A is L2-resident across the 112 blocks.
    {
        const int e = tid * VEC;
        *reinterpret_cast<int4*>(&sA[e]) = *reinterpret_cast<const int4*>(A + e);
    }
    __syncthreads();

    Acc8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    {   // chunk j = 0 with the prefetched payload; the LDS.128 is issued after the LDGs
        __half2 ah[4];
        load_a8(ah, &sA[UNROLL * g]);
#pragma unroll
        for (int t = 0; t < UNROLL / 2; ++t) {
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
        __half2 ah[4];
        load_a8(ah, &sA[ASTEP * j + UNROLL * g]);   // 16 B aligned: one LDS.128
#pragma unroll
        for (int t = 0; t < UNROLL / 2; ++t) {
            const float2 f = __half22float2(ah[t]);
            accum8(acc, f.x, v[2 * t]);
            accum8(acc, f.y, v[2 * t + 1]);
        }
        bp += CHSTEP;
    }

    // ---- zero-DRAM epilogue, two-phase fold: sA is dead, reuse it as REDROW x BN FP32 ----
    __syncthreads();
    float* red = reinterpret_cast<float*>(sA);   // 16 x 256 FP32 = 16384 B = exactly sA
    const int col = s * VEC;                     // 32 B aligned within a row

    if (g < REDROW) {
        float* mine = red + g * BN + col;
        *reinterpret_cast<float4*>(mine)     = make_float4(acc.a0, acc.a1, acc.a2, acc.a3);
        *reinterpret_cast<float4*>(mine + 4) = make_float4(acc.a4, acc.a5, acc.a6, acc.a7);
    }
    __syncthreads();

    if (g >= REDROW) {
        const int r = g - REDROW;
        const float* src = red + r * BN + col;
        float* dst = red + r * BN + col;
        const float4 p0 = *reinterpret_cast<const float4*>(src);
        const float4 p1 = *reinterpret_cast<const float4*>(src + 4);
        *reinterpret_cast<float4*>(dst) =
            make_float4(p0.x + acc.a0, p0.y + acc.a1, p0.z + acc.a2, p0.w + acc.a3);
        *reinterpret_cast<float4*>(dst + 4) =
            make_float4(p1.x + acc.a4, p1.y + acc.a5, p1.z + acc.a6, p1.w + acc.a7);
    }
    __syncthreads();

    if (tid < BN) {
        float sum = 0.f;
#pragma unroll
        for (int q = 0; q < REDROW; ++q) sum += red[q * BN + tid];  // conflict free, stride 256
        C[n0 + tid] = sum;
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_decode;
    gemm_kernel<<<NB, THREADS, 0, stream>>>(A, B, C);
}
