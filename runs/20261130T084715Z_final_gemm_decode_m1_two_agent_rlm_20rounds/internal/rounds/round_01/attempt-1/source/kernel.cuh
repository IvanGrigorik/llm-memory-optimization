
// Round 1: DRAM-streaming split-K kernel for the M=1 decode GEMM C = A*B (M=1, N=28672, K=8192).
// Only this file is editable.
//
// What changed vs round 0 (and why):
//  * M=1 makes the tensor-core math irrelevant (2*N*K FLOPs ~ 0.5% of the DRAM time), while round 0
//    was limited by 16-way bank conflicts on the WMMA B-fragment loads and by synchronous staging of
//    B through shared memory.  So B is now streamed straight into registers with 16 B vector loads
//    (LDG.128, 512 B per warp request) and there is no shared-memory B tile at all -> no bank
//    conflicts and no producer/consumer barrier in the hot loop.
//  * K is split into SPLIT=32 chunks so that 14 * 32 = 448 blocks run concurrently (round 0 had 448
//    blocks of 128 threads but only 0.45 waves of useful work); each block streams one contiguous
//    4 KB window per k row, and the 32 k-chunks of a row are read simultaneously, so the concurrent
//    footprint is a compact 32-row band of B.
//  * FP32 register accumulation (8 columns per thread), then a tiny reduction kernel folds the 32
//    partial rows into C (no grid-wide barrier inside gemm_kernel, no atomics).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace gemm_decode {
constexpr int M = 1, N = 28672, K = 8192;  // the only shape this kernel must handle
constexpr int THREADS = 256;
constexpr int VEC = 8;                     // halves per thread per k row -> 16 B loads
constexpr int BN = THREADS * VEC;          // 2048 columns per block
constexpr int NB = N / BN;                 // 14 column blocks
constexpr int SPLIT = 32;                  // split-K chunks
constexpr int KC = K / SPLIT;              // 256 k rows per block
constexpr int UNROLL = 4;                  // k rows in flight per thread
constexpr int RED_THREADS = 256;
constexpr int RED_BLOCKS = N / 4 / RED_THREADS;  // 28 blocks, float4 per thread

static_assert(KC == THREADS, "one A element per thread");
static_assert(KC % UNROLL == 0, "k loop must be exact");
static_assert(N % BN == 0 && N % 4 == 0, "N must tile exactly");
static_assert(K % SPLIT == 0, "K must tile exactly");

__device__ __align__(16) float g_partial[SPLIT * N];  // 3.6 MB scratch: one row per split chunk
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

// C[M,N] = A[M,K] * B[K,N], M = 1, row-major.  Writes the 32 split-K partials to g_partial.
__global__ void __launch_bounds__(gemm_decode::THREADS, 4)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gemm_decode;
    __shared__ float As[KC];  // this block's 256 A values, broadcast from shared (conflict free)
    (void)C;                  // C is written by reduce_kernel

    const int tid = threadIdx.x;
    const int bn = blockIdx.x;
    const int ks = blockIdx.y;             // split-K chunk: k = ks + SPLIT * i
    const int n = bn * BN + tid * VEC;     // 8 consecutive columns per thread

    As[tid] = __half2float(A[ks + SPLIT * tid]);
    __syncthreads();

    Acc8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const std::size_t KSTEP = static_cast<std::size_t>(SPLIT) * N;  // one SPLIT stride in halves
    const __half* bp = B + static_cast<std::size_t>(ks) * N + n;

    for (int t = 0; t < KC; t += UNROLL) {
        const Half8 v0 = *reinterpret_cast<const Half8*>(bp);
        const Half8 v1 = *reinterpret_cast<const Half8*>(bp + KSTEP);
        const Half8 v2 = *reinterpret_cast<const Half8*>(bp + 2 * KSTEP);
        const Half8 v3 = *reinterpret_cast<const Half8*>(bp + 3 * KSTEP);
        accum8(acc, As[t + 0], v0);
        accum8(acc, As[t + 1], v1);
        accum8(acc, As[t + 2], v2);
        accum8(acc, As[t + 3], v3);
        bp += 4 * KSTEP;
    }

    float* out = g_partial + static_cast<std::size_t>(ks) * N + n;
    float4* o = reinterpret_cast<float4*>(out);
    o[0] = make_float4(acc.a0, acc.a1, acc.a2, acc.a3);
    o[1] = make_float4(acc.a4, acc.a5, acc.a6, acc.a7);
}

// Folds the SPLIT partial rows of g_partial into C (float4 per thread, fully coalesced).
__global__ void __launch_bounds__(gemm_decode::RED_THREADS)
reduce_kernel(const float* __restrict__ P, float* __restrict__ C) {
    using namespace gemm_decode;
    constexpr int STRIDE4 = N / 4;
    const int i = blockIdx.x * RED_THREADS + threadIdx.x;  // index in float4 units
    if (i >= STRIDE4) return;
    const float4* p = reinterpret_cast<const float4*>(P) + i;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
    for (int ks = 0; ks < SPLIT; ++ks) {
        const float4 t = p[static_cast<std::size_t>(ks) * STRIDE4];
        s.x += t.x;
        s.y += t.y;
        s.z += t.z;
        s.w += t.w;
    }
    reinterpret_cast<float4*>(C)[i] = s;
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_decode;
    const dim3 grid(NB, SPLIT);
    gemm_kernel<<<grid, THREADS, 0, stream>>>(A, B, C);
    reduce_kernel<<<RED_BLOCKS, RED_THREADS, 0, stream>>>(g_partial, C);
}
