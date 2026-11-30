// Round 9 = round 7 (0.5313 ms, 880 GB/s, DRAM read 96.6 % of peak, DRAM active 97.1 %,
// ideal sectors, 93 regs, no spill) with ONE change: a true double-buffered, software-pipelined
// k loop.  C[1,N] = A[1,K] * B[K,N], N = 28672, K = 8192, A/B FP16, C FP32 (single shape).
//
// Rounds 6/7/8 all landed at 0.531 ms with DRAM ~97 % busy, so warps, occupancy, registers and
// instruction mix are irrelevant; the residual loss is request-supply gaps at iteration
// boundaries (one buffer per iteration => drain the LSU queue every 8/16 loads, long_scoreboard 88).
//
// Change: TWO rotating 8 x int4 load buffers.  The next chunk's 8 LDG.E.EF.128 are issued BEFORE
// the current chunk is accumulated, so each warp always has one buffer in flight while it
// consumes the other; no register-to-register copies (the loop is unrolled by 2 with bufA/bufB
// alternating roles).  UNROLL 16 -> 8, so a chunk is ASTEP = KGRP*UNROLL = 128 k rows, NCHUNK = 64,
// and group g of chunk j owns the 8 CONSECUTIVE rows [128j + 8g, +8): one 16 B vector = one
// LDS.128 per chunk for the A broadcast (round 7's scheme, rescaled).
//
// Chunk schedule (64 issues, 64 consumes, verified by construction):
//   prologue            : issue 0 -> bufA
//   j = 1,3,..,61 (x31) : issue j -> bufB, consume j-1 <- bufA, issue j+1 -> bufA, consume j <- bufB
//   tail                : issue 63 -> bufB, consume 62 <- bufA, consume 63 <- bufB
//
// Everything else is byte-identical to round 7: BN = 256, NB = 112 blocks (one balanced wave),
// THREADS = 512, NSLOT = 32 (a warp = one k row = one 512 B run), VEC = 8, __launch_bounds__(512),
// __ldcs int4 B loads (streaming, read once), 16 KB sA staged once with int4 (APASS = 2) and the
// first chunk's B loads issued before that staging + barrier, no __syncthreads() in the k loop,
// accum8 = __half22float2 + 8 FP32 fmaf, zero-DRAM in-block split-K epilogue (sA as 16 x 256
// FP32 partials, two float4 stores, 256 threads sum 16 and write C).
//
// Exact: 112*256 = 28672, 16 groups * 8 rows * 64 chunks = 8192 = K, 512 rows/thread.
// Payload registers: 2 buffers * 8 int4 = 64, plus ~30 overhead -> ~95 of the 128 allowed.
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
constexpr int UNROLL  = 8;                   // consecutive k rows per chunk (= one A vector)
constexpr int ASTEP   = KGRP * UNROLL;       // 128 k rows per chunk
constexpr int NCHUNK  = K / ASTEP;           // 64 chunks over K
constexpr int APASS   = K / (THREADS * VEC); // 2 passes to stage the whole A row

static_assert(N % BN == 0, "N must tile exactly");
static_assert(NSLOT * VEC == BN, "one 16 B chunk per slot");
static_assert(NSLOT * KGRP == THREADS, "thread grid must tile");
static_assert(NSLOT == 32, "one warp must cover exactly one k row (512 B run)");
static_assert(K % KGRP == 0, "K must split exactly");
static_assert(K % ASTEP == 0, "chunks must tile K");
static_assert(ASTEP == KGRP * UNROLL, "chunk = groups x rows");
static_assert(KC == NCHUNK * UNROLL, "k loop must be exact");
static_assert(NCHUNK == 64, "64 chunks: 1 prologue + 31*2 + 1 tail issues");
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
    const int g   = tid / NSLOT;         // k group == warp id
    const int n0  = blockIdx.x * BN;     // first column of this block

    // chunk j covers rows [ASTEP*j, +ASTEP); group g takes the UNROLL consecutive rows ASTEP*j+UNROLL*g
    const __half* bp = B + static_cast<std::size_t>(UNROLL * g) * N + (n0 + s * VEC);
    const std::size_t CHSTEP = static_cast<std::size_t>(ASTEP) * N;  // one chunk of k rows

    int4 bufA[UNROLL], bufB[UNROLL];     // two rotating payload buffers (software pipeline)

    // ---- prologue: chunk 0 into bufA, issued BEFORE staging A ----
#pragma unroll
    for (int u = 0; u < UNROLL; ++u)     // streaming: B is read once, never reused
        bufA[u] = __ldcs(reinterpret_cast<const int4*>(bp + static_cast<std::size_t>(u) * N));
    bp += CHSTEP;                        // -> chunk 1

    // Stage A once (2 passes of 512 threads x 16 B); A is L2-resident across the 112 blocks.
#pragma unroll
    for (int p = 0; p < APASS; ++p) {
        const int e = (p * THREADS + tid) * VEC;
        *reinterpret_cast<int4*>(&sA[e]) = *reinterpret_cast<const int4*>(A + e);
    }
    __syncthreads();

    Acc8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // ---- steady state: unrolled by 2 so bufA/bufB swap roles with no register copies ----
#pragma unroll 1
    for (int j = 1; j < NCHUNK - 1; j += 2) {   // j = 1, 3, ..., 61
        // issue chunk j into bufB (bp -> chunk j)
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)
            bufB[u] = __ldcs(reinterpret_cast<const int4*>(bp + static_cast<std::size_t>(u) * N));
        bp += CHSTEP;
        {   // consume chunk j-1 from bufA; one LDS.128 = 8 consecutive A values
            const int4 av = *reinterpret_cast<const int4*>(&sA[ASTEP * (j - 1) + UNROLL * g]);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&av.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&av.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&av.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&av.w));
            accum8(acc, f0.x, bufA[0]);
            accum8(acc, f0.y, bufA[1]);
            accum8(acc, f1.x, bufA[2]);
            accum8(acc, f1.y, bufA[3]);
            accum8(acc, f2.x, bufA[4]);
            accum8(acc, f2.y, bufA[5]);
            accum8(acc, f3.x, bufA[6]);
            accum8(acc, f3.y, bufA[7]);
        }
        // issue chunk j+1 into bufA (bp -> chunk j+1)
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)
            bufA[u] = __ldcs(reinterpret_cast<const int4*>(bp + static_cast<std::size_t>(u) * N));
        bp += CHSTEP;
        {   // consume chunk j from bufB
            const int4 av = *reinterpret_cast<const int4*>(&sA[ASTEP * j + UNROLL * g]);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&av.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&av.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&av.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&av.w));
            accum8(acc, f0.x, bufB[0]);
            accum8(acc, f0.y, bufB[1]);
            accum8(acc, f1.x, bufB[2]);
            accum8(acc, f1.y, bufB[3]);
            accum8(acc, f2.x, bufB[4]);
            accum8(acc, f2.y, bufB[5]);
            accum8(acc, f3.x, bufB[6]);
            accum8(acc, f3.y, bufB[7]);
        }
    }
    // after the loop bufA holds chunk NCHUNK-2 = 62 and bp points at chunk NCHUNK-1 = 63
    {
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)   // issue chunk 63 into bufB
            bufB[u] = __ldcs(reinterpret_cast<const int4*>(bp + static_cast<std::size_t>(u) * N));
        const int4 av0 = *reinterpret_cast<const int4*>(&sA[ASTEP * (NCHUNK - 2) + UNROLL * g]);
        const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&av0.x));
        const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&av0.y));
        const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&av0.z));
        const float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&av0.w));
        accum8(acc, g0.x, bufA[0]);   // consume chunk 62 from bufA
        accum8(acc, g0.y, bufA[1]);
        accum8(acc, g1.x, bufA[2]);
        accum8(acc, g1.y, bufA[3]);
        accum8(acc, g2.x, bufA[4]);
        accum8(acc, g2.y, bufA[5]);
        accum8(acc, g3.x, bufA[6]);
        accum8(acc, g3.y, bufA[7]);

        const int4 av1 = *reinterpret_cast<const int4*>(&sA[ASTEP * (NCHUNK - 1) + UNROLL * g]);
        const float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(&av1.x));
        const float2 h1 = __half22float2(*reinterpret_cast<const __half2*>(&av1.y));
        const float2 h2 = __half22float2(*reinterpret_cast<const __half2*>(&av1.z));
        const float2 h3 = __half22float2(*reinterpret_cast<const __half2*>(&av1.w));
        accum8(acc, h0.x, bufB[0]);   // consume chunk 63 from bufB
        accum8(acc, h0.y, bufB[1]);
        accum8(acc, h1.x, bufB[2]);
        accum8(acc, h1.y, bufB[3]);
        accum8(acc, h2.x, bufB[4]);
        accum8(acc, h2.y, bufB[5]);
        accum8(acc, h3.x, bufB[6]);
        accum8(acc, h3.y, bufB[7]);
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
