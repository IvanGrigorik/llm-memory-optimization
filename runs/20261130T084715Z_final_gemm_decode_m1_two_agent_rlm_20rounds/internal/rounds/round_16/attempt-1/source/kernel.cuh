// Round 16 = round 10 (0.5305 ms, 93 regs, no spill, DRAM read 96.6 % of sustained peak,
// DRAM active 97.2 %) with ONE change: per-block k-chunk rotation.
//
//  * Every block used to start at k = 0 and walk the k axis in lockstep, so at any instant the
//    whole GPU hammered a narrow band of ASTEP = 256 k rows.  Now block blockIdx.x starts at
//    chunk r0 = blockIdx.x % NCHUNK (32 chunks, so 112 blocks spread over all 32 positions) and
//    visits the chunks cyclically: cj = (j + r0) & (NCHUNK - 1).  This gives the DRAM
//    controller ~32 independent row/bank streams instead of ~1, which is the only idle time
//    left (refresh / bank turnaround).
//
//  * Each thread still owns exactly the same k rows (its group's 512 rows), only in a rotated
//    order, so coverage is identical; the inner u-loop order inside a chunk is untouched.
//
// Unchanged from round 10: BN = 256, NB = 112 blocks (one balanced wave, one block/SM),
// THREADS = 512, VEC = 8, NSLOT = 32 (s = tid%32, g = tid/32 = warp id, so a warp load stays
// one contiguous 512 B run of ONE k row), KGRP = 16, KC = 512, UNROLL = 16, ASTEP = 256,
// NCHUNK = 32, __launch_bounds__(512), __ldcs + int4 for every B load, __ldg + int4 for A
// (no staging, no prologue barrier), accum8 = __half22float2 + 8 FP32 fmaf, __stcs C stores,
// the 16 KB sA reduce buffer with its two __syncthreads(), one launch, no atomics.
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
static_assert((NCHUNK & (NCHUNK - 1)) == 0, "rotation uses a power-of-two chunk mask");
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

// Two 16 B read-only global loads fetch the 16 consecutive A values this iteration needs.
// Whole warp shares the same address (g = warp id), so each LDG is a warp broadcast.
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

    // chunk cj covers rows [ASTEP*cj, +ASTEP); group g takes the 16 consecutive rows ASTEP*cj+16g
    const __half* bp = B + static_cast<std::size_t>(UNROLL * g) * N + (n0 + s * VEC);

    // per-block rotation: this block starts at its own chunk and walks cyclically
    const int r0 = blockIdx.x & (NCHUNK - 1);    // 0..31, spread over all 32 chunks

    // ---- no A staging, no barrier: the first 16 B loads are the first instructions ----
    int4 v0[UNROLL];
    {
        const std::size_t c0 = static_cast<std::size_t>(ASTEP * r0) * N;
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)   // streaming: B is read once, never reused
            v0[u] = __ldcs(reinterpret_cast<const int4*>(bp + c0 + static_cast<std::size_t>(u) * N));
    }

    Acc8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    {   // chunk r0 with the prefetched payload; A read from L1 after the LDGs are in flight
        __half2 ah[8];
        load_a16(ah, A + ASTEP * r0 + UNROLL * g);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float2 f = __half22float2(ah[t]);
            accum8(acc, f.x, v0[2 * t]);
            accum8(acc, f.y, v0[2 * t + 1]);
        }
    }

    for (int j = 1; j < NCHUNK; ++j) {
        const int cj = (j + r0) & (NCHUNK - 1);          // rotated chunk index
        const __half* bq = bp + static_cast<std::size_t>(ASTEP * cj) * N;
        int4 v[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)
            v[u] = __ldcs(reinterpret_cast<const int4*>(bq + static_cast<std::size_t>(u) * N));
        __half2 ah[8];
        load_a16(ah, A + ASTEP * cj + UNROLL * g);   // 32 B aligned, warp-broadcast L1 hit
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            const float2 f = __half22float2(ah[t]);
            accum8(acc, f.x, v[2 * t]);
            accum8(acc, f.y, v[2 * t + 1]);
        }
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
