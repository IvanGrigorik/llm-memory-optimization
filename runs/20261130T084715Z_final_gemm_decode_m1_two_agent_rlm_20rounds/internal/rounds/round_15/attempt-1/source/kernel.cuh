// Round 15 = round 10 (0.5305 ms, DRAM read 96.7 % of peak, DRAM active 97.2 %, ideal bytes)
// with ONE change: the k loop is fully unrolled, so the whole 512-load body is straight-line
// code with no loop counter, no back edge and no per-iteration pointer arithmetic.
//
//  * UNROLL = 8, ASTEP = KGRP * UNROLL = 128 k rows per chunk, NCHUNK = K / ASTEP = 64 chunks;
//    each thread still covers 8 * 64 = 512 k rows (coverage unchanged and exact).
//  * `#pragma unroll` on the outer loop expands all 64 chunks: ptxas sees one long
//    basic block and can hoist loads across former chunk boundaries instead of waiting for
//    the loop back edge.  All addresses are compile-time offsets from one base pointer.
//  * 8 consecutive k rows per thread per chunk -> A is a single 16 B __ldg (warp broadcast,
//    L1 resident), no staging, no prologue barrier.
//
// Unchanged from round 10: BN = 256, NB = 112 blocks (one balanced wave, one block/SM),
// THREADS = 512, VEC = 8, NSLOT = 32 (a warp load is one contiguous 512 B run of one k row),
// KGRP = 16, int4 __ldcs streaming B loads, accum8 = __half22float2 + 8 FP32 fmaf, __stcs C
// stores, no barrier in the k loop, and the byte-identical zero-DRAM in-block split-K epilogue
// that reuses sA as a 16 x 256 FP32 partial buffer.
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
constexpr int UNROLL  = 8;                   // consecutive k rows per chunk
constexpr int ASTEP   = KGRP * UNROLL;        // 128 k rows per chunk
constexpr int NCHUNK  = K / ASTEP;           // 64 chunks over K (fully unrolled)

static_assert(N % BN == 0, "N must tile exactly");
static_assert(NSLOT * VEC == BN, "one 16 B chunk per slot");
static_assert(NSLOT * KGRP == THREADS, "thread grid must tile");
static_assert(NSLOT == 32, "one warp must cover exactly one k row (512 B run)");
static_assert(KGRP * UNROLL == ASTEP, "chunk = groups x rows");
static_assert(K % ASTEP == 0, "chunks must tile K");
static_assert(NCHUNK == 64, "64 fully unrolled chunks");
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

// 8 consecutive A halves of one chunk -> 8 floats.  Constant indices only, so the array
// stays in registers (no local-memory address is ever taken).
__device__ __forceinline__ void unpack8(float (&a)[8], const int4& r) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&r.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&r.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&r.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&r.w));
    a[0] = f0.x; a[1] = f0.y; a[2] = f1.x; a[3] = f1.y;
    a[4] = f2.x; a[5] = f2.y; a[6] = f3.x; a[7] = f3.y;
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

    // chunk j covers rows [ASTEP*j, +ASTEP); group g takes the UNROLL consecutive rows
    // ASTEP*j + UNROLL*g, i.e. one 16 B A vector.  One base pointer, compile-time offsets.
    const __half* base = B + static_cast<std::size_t>(UNROLL * g) * N + (n0 + s * VEC);

    Acc8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // ---- the whole k loop is one straight-line body of 64 * 8 = 512 loads ----
#pragma unroll
    for (int j = 0; j < NCHUNK; ++j) {
        int4 v[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)   // streaming: B is read once, never reused
            v[u] = __ldcs(reinterpret_cast<const int4*>(
                base + static_cast<std::size_t>(ASTEP * j + u) * N));
        // A after the B loads so the LDGs are in flight first (L1 hit, warp broadcast)
        float av[8];
        unpack8(av, __ldg(reinterpret_cast<const int4*>(A + ASTEP * j + UNROLL * g)));
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) accum8(acc, av[u], v[u]);
    }

    // ---- zero-DRAM epilogue (byte-identical to round 10): sA is KGRP x BN FP32 partials ----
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
