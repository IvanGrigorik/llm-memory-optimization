// Round 7 = round 6 (0.531 ms, 879.9 GB/s, DRAM read 96.6 % of peak, DRAM active 97.1 %,
// ideal sectors, 93 regs, no spill) with ONE change: vectorized A broadcast.
// C[1,N] = A[1,K] * B[K,N], N = 28672, K = 8192, A/B FP16, C FP32 (single shape).
//
// Round 6 was at the DRAM wall, so the remaining loss is instruction-queue pressure:
// mio_throttle = 38.3 per issued instruction, because each iteration issued 16 LDG.128 for B
// but ALSO 16 scalar LDS.U16 (one broadcast A value per k row) -- doubling the MIO queue load.
//
// Change: give each thread UNROLL = 16 CONSECUTIVE k rows per iteration instead of rows
// KGRP apart, so its 16 A values are one contiguous 32 B run of sA and one LDS.128 pair
// (2 x LDS.128) fetches them all.  A reads drop 16 -> 2 LDS per iteration (MIO instructions
// per iteration 32 -> 18).  Coverage is exact:
//   group g of chunk j covers rows [256*j + 16*g, +16); 16 groups x 16 rows = 256 rows per
//   chunk, 32 chunks x 256 = 8192 = K, and each thread still covers 512 rows.
//
// Everything else is byte-identical to round 6:
//  * one balanced wave: BN = 256 => NB = 112 blocks of THREADS = 512, one block per SM;
//  * NSLOT = 32 => s = tid % 32, g = tid / 32 = warp id, so every warp load is one
//    contiguous 512 B run of a single k row; VEC = 8 halves per thread per row;
//  * UNROLL = 16 __ldcs (evict-first, streaming) int4 loads in flight per thread;
//  * A staged once into a 16 KB shared copy (APASS = 2 int4 passes), prologue prefetch of the
//    first 16 B loads issued BEFORE the A staging copy and its barrier;
//  * no __syncthreads() inside the k loop; accum8 = __half22float2 + 8 FP32 fmaf;
//  * zero-DRAM in-block split-K epilogue: sA reused as 16 x 256 FP32 partials (16384 B),
//    two float4 stores per thread, then 256 threads sum 16 partials and write C coalesced.
//
// Everything divides exactly: 112*256 = 28672, 16*512 = 8192, 32*16 = 512, 512*8*2 = 8192.
// No tails, no masks.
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
constexpr int APASS   = K / (THREADS * VEC); // 2 passes to stage the whole A row

static_assert(N % BN == 0, "N must tile exactly");
static_assert(NSLOT * VEC == BN, "one 16 B chunk per slot");
static_assert(NSLOT * KGRP == THREADS, "thread grid must tile");
static_assert(NSLOT == 32, "one warp must cover exactly one k row (512 B run)");
static_assert(K % KGRP == 0, "K must split exactly");
static_assert(K % ASTEP == 0, "chunks must tile K");
static_assert(ASTEP == KGRP * UNROLL, "chunk = groups x rows");
static_assert(KC == NCHUNK * UNROLL, "k loop must be exact");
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

// Two 16 B shared-memory loads fetch the 16 consecutive A values this iteration needs.
__device__ __forceinline__ void load_a16(__half2 (&ah)[8], const __half* p) {
    const int4 lo = *reinterpret_cast<const int4*>(p);      // halves 0..7
    const int4 hi = *reinterpret_cast<const int4*>(p + 8);  // halves 8..15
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
    __shared__ __align__(16) __half sA[K];  // whole A row, 16 KB; later reused as reduce buffer

    const int tid = threadIdx.x;
    const int s   = tid % NSLOT;         // column slot: columns n0 + s*8 .. +8
    const int g   = tid / NSLOT;         // k group == warp id
    const int n0  = blockIdx.x * BN;     // first column of this block

    // chunk j covers rows [ASTEP*j, +ASTEP); group g takes the 16 consecutive rows ASTEP*j+16g
    const __half* bp = B + static_cast<std::size_t>(UNROLL * g) * N + (n0 + s * VEC);
    const std::size_t CHSTEP = static_cast<std::size_t>(ASTEP) * N;  // one chunk of k rows

    // ---- prologue overlap: first UNROLL B loads in flight before staging A ----
    int4 v0[UNROLL];
#pragma unroll
    for (int u = 0; u < UNROLL; ++u)   // streaming: B is read once, never reused
        v0[u] = __ldcs(reinterpret_cast<const int4*>(bp + static_cast<std::size_t>(u) * N));

    // Stage A once (2 passes of 512 threads x 16 B); A is L2-resident across the 112 blocks.
#pragma unroll
    for (int p = 0; p < APASS; ++p) {
        const int e = (p * THREADS + tid) * VEC;
        *reinterpret_cast<int4*>(&sA[e]) = *reinterpret_cast<const int4*>(A + e);
    }
    __syncthreads();

    Acc8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    {   // chunk j = 0 with the prefetched payload; LDS issued after the LDGs are in flight
        __half2 ah[8];
        load_a16(ah, &sA[UNROLL * g]);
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
        load_a16(ah, &sA[ASTEP * j + UNROLL * g]);   // 32 B aligned: two LDS.128
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float2 f = __half22float2(ah[t]);
            accum8(acc, f.x, v[2 * t]);
            accum8(acc, f.y, v[2 * t + 1]);
        }
        bp += CHSTEP;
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
