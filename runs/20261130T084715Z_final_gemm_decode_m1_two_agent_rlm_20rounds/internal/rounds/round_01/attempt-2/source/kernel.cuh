
// Round 1 (repaired): DRAM-streaming kernel for the M=1 decode GEMM C = A*B (M=1, N=28672, K=8192).
// Only this file is editable.
//
// Strategy (vs round 0, which was limited by 16-way bank conflicts on the WMMA B-fragment loads and by
// synchronous global->shared staging of B):
//  * M=1 makes the tensor math irrelevant (0.5% of the DRAM time), so B is streamed straight into
//    registers with 16 B vector loads (LDG.128) and accumulated in FP32.  There is no shared-memory
//    B tile at all -> no bank conflicts and no producer/consumer barrier inside the k loop; the only
//    barriers are once before the k loop (A staging) and in the epilogue.
//  * Split-K is done *inside* the block: a block owns BN=64 contiguous columns and splits the 8192 k
//    rows over KSPL=32 thread groups (8 column slots x 32 k groups = 256 threads).  That gives
//    N/BN = 448 blocks, all resident at once (<=4 blocks/SM), so gemm_kernel alone writes every
//    element of C - no scratch buffer, no second kernel, nothing to synchronise across launches.
//  * Each thread keeps 8 FP32 accumulators for 8 columns, UNROLL=4 independent k rows in flight
//    (hides DRAM latency without cp.async), A broadcast from shared memory (16 KB, read-only).
//  * k rows are interleaved (row = g + 32*i), so at any moment the block reads one compact 32-row
//    band of B, and B is read exactly once overall.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace gemm_decode {
constexpr int M = 1, N = 28672, K = 8192;  // the only shape this kernel must handle
constexpr int VEC = 8;                     // halves per thread per k row -> one 16 B load
constexpr int SLOTS = 8;                   // column slots per block
constexpr int BN = SLOTS * VEC;            // 64 contiguous columns per block
constexpr int NB = N / BN;                 // 448 blocks
constexpr int KSPL = 32;                   // k groups inside a block
constexpr int THREADS = SLOTS * KSPL;      // 256 threads
constexpr int KC = K / KSPL;               // 256 k rows per group
constexpr int UNROLL = 4;                  // independent loads in flight per thread
constexpr int APASS = K / (THREADS * VEC);  // 4 passes to stage the whole A row

static_assert(N % BN == 0, "N must tile exactly");
static_assert(K % KSPL == 0, "K must tile exactly");
static_assert(KC % UNROLL == 0, "k loop must be exact");
static_assert(THREADS * VEC * APASS == K, "A staging must cover A exactly");
}  // namespace gemm_decode

struct __align__(16) Half8 { __half2 x, y, z, w; };  // 8 halves = one 16 B vector load

struct Acc8 { float a0, a1, a2, a3, a4, a5, a6, a7; };

__device__ __forceinline__ void accum8(Acc8& c, float a, const Half8& h) {
    const float2 f0 = __half22float2(h.x);
    c.a0 = fmaf(a, f0.x, c.a0);
    c.a1 = fmaf(a, f0.y, c.a1);
    const float2 f1 = __half22float2(h.y);
    c.a2 = fmaf(a, f1.x, c.a2);
    c.a3 = fmaf(a, f1.y, c.a3);
    const float2 f2 = __half22float2(h.z);
    c.a4 = fmaf(a, f2.x, c.a4);
    c.a5 = fmaf(a, f2.y, c.a5);
    const float2 f3 = __half22float2(h.w);
    c.a6 = fmaf(a, f3.x, c.a6);
    c.a7 = fmaf(a, f3.y, c.a7);
}

// C[M,N] = A[M,K] * B[K,N], M = 1, row-major.  Every C element is written by this kernel.
__global__ void __launch_bounds__(gemm_decode::THREADS, 4)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gemm_decode;
    __shared__ __align__(16) __half sA[K];  // whole A row (16 KB); reused as the reduce buffer

    const int tid = threadIdx.x;
    const int s = tid % SLOTS;   // column slot: 8 columns starting at s*8
    const int g = tid / SLOTS;   // k group: k rows g, g+32, g+64, ...
    const int n0 = blockIdx.x * BN;

    // Stage A into shared memory (broadcast reads later, no bank conflicts).
    for (int p = 0; p < APASS; ++p) {
        const int e = (p * THREADS + tid) * VEC;
        *reinterpret_cast<Half8*>(&sA[e]) = *reinterpret_cast<const Half8*>(A + e);
    }
    __syncthreads();

    Acc8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const std::size_t KSTEP = static_cast<std::size_t>(KSPL) * N;  // distance between the k rows of a thread
    const __half* bp = B + static_cast<std::size_t>(g) * N + (n0 + s * VEC);

    for (int i = 0; i < KC; i += UNROLL) {
        const Half8 v0 = *reinterpret_cast<const Half8*>(bp);
        const Half8 v1 = *reinterpret_cast<const Half8*>(bp + KSTEP);
        const Half8 v2 = *reinterpret_cast<const Half8*>(bp + 2 * KSTEP);
        const Half8 v3 = *reinterpret_cast<const Half8*>(bp + 3 * KSTEP);
        accum8(acc, __half2float(sA[g + KSPL * (i + 0)]), v0);
        accum8(acc, __half2float(sA[g + KSPL * (i + 1)]), v1);
        accum8(acc, __half2float(sA[g + KSPL * (i + 2)]), v2);
        accum8(acc, __half2float(sA[g + KSPL * (i + 3)]), v3);
        bp += UNROLL * KSTEP;
    }

    // Fold the KSPL partial sums: sA is dead now, reuse it as the 32 x 64 float reduction buffer.
    __syncthreads();
    float* red = reinterpret_cast<float*>(sA);
    float* mine = red + g * BN + s * VEC;
    mine[0] = acc.a0;
    mine[1] = acc.a1;
    mine[2] = acc.a2;
    mine[3] = acc.a3;
    mine[4] = acc.a4;
    mine[5] = acc.a5;
    mine[6] = acc.a6;
    mine[7] = acc.a7;
    __syncthreads();

    if (tid < BN) {  // one thread per output column, coalesced float stores
        float sum = 0.f;
#pragma unroll
        for (int q = 0; q < KSPL; ++q) sum += red[q * BN + tid];
        C[n0 + tid] = sum;
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_decode;
    gemm_kernel<<<NB, THREADS, 0, stream>>>(A, B, C);
}
