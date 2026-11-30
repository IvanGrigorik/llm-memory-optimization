// Round 3: zero-partial in-block split-K epilogue on top of round 2's ideal int4 load path.
// C[1,N] = A[1,K] * B[K,N], N = 28672, K = 8192, A/B FP16, C FP32 (single shape).
//
// What changed vs round 2 (0.5435 ms, 1.437x):
//  * Cross-block split-K + FP32 partial buffer + reduce_kernel are GONE.  Split-K now lives
//    inside the block (round 1 scheme), so gemm_kernel alone writes every C element: no
//    scratch buffer, no second launch, no static/__device__ state, no 7.3 MB partial round-trip.
//  * New decomposition: BN = 128 columns/block, NB = 224 blocks (grid = 224), THREADS = 256,
//    16 column slots (s = tid % 16, 8 halves each) x 16 k groups (g = tid / 16).
//    Each thread streams KC = 512 k rows, 16 B each, with k stride KGRP*N = 16*N.
//    All 224 blocks are resident (2 blocks/SM x 142 SMs = 284 slots) -> one single wave,
//    B read exactly once (224 * 128 cols * 8192 rows * 2 B = 448 MB), ideal sectors.
//  * __ldcs (streaming / evict-first) for the B loads: B has zero reuse, so it must not thrash
//    the 100 MB L2.  Still one 128-bit LDG.E.128.STRONG...CS per 16 B.
//  * Kept from round 2: int4 global loads, 8 independent loads in flight (UNROLL = 8),
//    FP32 fmaf accumulation, A row staged once into 16 KB shared via int4 + one __syncthreads().
//  * Epilogue: sA is reused as a 16 x 128 float reduce buffer (8 KB of the 16 KB), summed by
//    128 threads and written coalesced to C.  Zero DRAM traffic beyond C itself.
//
// Everything divides exactly: 224*128 = 28672, 16*512 = 8192, 512/8 = 64, 4*256*8 = 8192.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace gemm_decode {
constexpr int M = 1, N = 28672, K = 8192;   // the only shape this kernel must handle

constexpr int VEC     = 8;                  // halves per thread per k row -> one 16 B load
constexpr int BN      = 128;                // contiguous columns owned by one block
constexpr int NB      = N / BN;             // 224 column blocks (grid.x)
constexpr int THREADS = 256;
constexpr int NSLOT   = BN / VEC;           // 16 column slots
constexpr int KGRP    = THREADS / NSLOT;    // 16 in-block split-K groups
constexpr int KC      = K / KGRP;           // 512 k rows per thread
constexpr int UNROLL  = 8;                  // independent 16 B loads in flight per thread
constexpr int APASS   = K / (THREADS * VEC); // 4 passes to stage the whole A row

static_assert(N % BN == 0, "N must tile exactly");
static_assert(NSLOT * VEC == BN, "one 16 B chunk per slot");
static_assert(NSLOT * KGRP == THREADS, "thread grid must tile");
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

// Writes its 128 columns of C directly: in-block split-K reduction, no partials in DRAM.
__global__ void __launch_bounds__(gemm_decode::THREADS, 2)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gemm_decode;
    __shared__ __align__(16) __half sA[K];  // whole A row, 16 KB; later reused as reduce buffer

    const int tid = threadIdx.x;
    const int s   = tid % NSLOT;         // column slot: columns n0 + s*8 .. +8
    const int g   = tid / NSLOT;         // k group: k rows g, g+16, g+32, ...
    const int n0  = blockIdx.x * BN;     // first column of this block

    // Stage A once (4 passes of 256 threads x 16 B), then broadcast-read it from shared.
#pragma unroll
    for (int p = 0; p < APASS; ++p) {
        const int e = (p * THREADS + tid) * VEC;
        *reinterpret_cast<int4*>(&sA[e]) = *reinterpret_cast<const int4*>(A + e);
    }
    __syncthreads();

    Acc8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const std::size_t KSTEP = static_cast<std::size_t>(KGRP) * N;   // 16 k rows apart
    const __half* bp = B + static_cast<std::size_t>(g) * N + (n0 + s * VEC);
    int ai = g;                                                     // sA index of load u=0

    for (int i = 0; i < KC; i += UNROLL) {
        int4 v[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)  // streaming: B is read once, never reused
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
        for (int q = 0; q < KGRP; ++q) sum += red[q * BN + tid];  // conflict free, stride 128
        C[n0 + tid] = sum;
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_decode;
    gemm_kernel<<<NB, THREADS, 0, stream>>>(A, B, C);
}
