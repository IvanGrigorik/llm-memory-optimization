
// Round 2: DRAM-read-efficiency rewrite of the round 1 streaming decode GEMM
// C[1,N] = A[1,K] * B[K,N], N = 28672, K = 8192, A/B FP16, C FP32.
//
// What changed vs round 1 (0.5418 ms, 94.4 % of DRAM peak, correct):
//  * DEFECT 1 fixed: B (and A) are now loaded through `int4`, never through a struct of
//    __half2.  ptxas had split the old `Half8` dereference into four 32-bit LDG.E.CONSTANT,
//    costing 4x the L1 sector traffic (59.6 M sectors vs the 14.7 M ideal).  Now one
//    LDG.E.128 per 16 B.
//  * DEFECT 2 fixed: the block owns BN = 4096 contiguous columns (not 64), so a k-row of a
//    block is one contiguous 8 KB run that a single 512-thread block reads with coalesced
//    512 B warp instructions.  BN*2 B = 8 KB per k-row -> far better DRAM row-buffer reuse.
//  * Split-K moved across blocks: grid = (N/BN = 7) x (KSPL = 32) = 224 blocks, each owning
//    KC = 256 *consecutive* k rows, so the in-block k stride is plain N.
//  * Per-thread MLP raised from 4 to 8 independent 16 B loads in flight (UNROLL = 8).
//  * Epilogue: each block writes its 32 split-K partials for its 4096 columns to a FP32
//    scratch buffer; a second, tiny `reduce_kernel` on the same stream sums them into C.
//    The buffer is a `static` pointer malloc'd once inside launch_gemm (no __device__ global).
//
// Everything divides exactly: 7*4096 = 28672, 32*256 = 8192, 512*8 = 4096, 28*256*4 = 28672.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace gemm_decode {
constexpr int M = 1, N = 28672, K = 8192;   // the only shape this kernel must handle

constexpr int VEC     = 8;                  // halves per thread per k row -> one 16 B load
constexpr int BN      = 4096;               // contiguous columns owned by one block (8 KB/k-row)
constexpr int NB      = N / BN;             // 7 column blocks
constexpr int THREADS = BN / VEC;           // 512 threads -> exactly one 16 B chunk per k row
constexpr int KSPL    = 32;                 // cross-block split-K factor
constexpr int KC      = K / KSPL;           // 256 consecutive k rows per block
constexpr int UNROLL  = 8;                  // independent 16 B loads in flight per thread
constexpr int APASS   = K / (THREADS * VEC); // 2 passes to stage the whole A row

constexpr int RED_THREADS = 256;
constexpr int RED_BLOCKS  = N / (RED_THREADS * 4);  // 28 blocks, float4 per thread, no tail

static_assert(N % BN == 0, "N must tile exactly");
static_assert(BN == THREADS * VEC, "one 16 B chunk per thread per k row");
static_assert(K % KSPL == 0, "K must tile exactly");
static_assert(KC % UNROLL == 0, "k loop must be exact");
static_assert(THREADS * VEC * APASS == K, "A staging must cover A exactly");
static_assert(RED_BLOCKS * RED_THREADS * 4 == N, "reduce must cover N exactly");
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

// Writes the KSPL split-K partials of its 4096 columns: P[ks][n0 + tid*8 .. +8).
__global__ void __launch_bounds__(gemm_decode::THREADS, 2)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ P) {
    using namespace gemm_decode;
    __shared__ __align__(16) __half sA[K];  // whole A row, 16 KB, read-only broadcast

    const int tid = threadIdx.x;
    const int ks  = blockIdx.y;          // split-K slice: k rows [ks*KC, ks*KC+KC)
    const int n0  = blockIdx.x * BN;     // first column of this block
    const int k0  = ks * KC;

    // Stage A once (2 passes of 512 threads x 16 B), then broadcast-read it from shared.
#pragma unroll
    for (int p = 0; p < APASS; ++p) {
        const int e = (p * THREADS + tid) * VEC;
        *reinterpret_cast<int4*>(&sA[e]) = *reinterpret_cast<const int4*>(A + e);
    }
    __syncthreads();

    Acc8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // The block's k rows are consecutive, so the in-block k stride is plain N halves.
    const __half* bp = B + static_cast<std::size_t>(k0) * N + (n0 + tid * VEC);

    for (int i = 0; i < KC; i += UNROLL) {
        int4 v[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)
            v[u] = *reinterpret_cast<const int4*>(bp + static_cast<std::size_t>(u) * N);
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)
            accum8(acc, __half2float(sA[k0 + i + u]), v[u]);
        bp += static_cast<std::size_t>(UNROLL) * N;
    }

    // 16 B-aligned: N % 4 == 0 and the column offset is a multiple of 8 floats.
    float* out = P + static_cast<std::size_t>(ks) * N + (n0 + tid * VEC);
    *reinterpret_cast<float4*>(out)     = make_float4(acc.a0, acc.a1, acc.a2, acc.a3);
    *reinterpret_cast<float4*>(out + 4) = make_float4(acc.a4, acc.a5, acc.a6, acc.a7);
}

// Deterministic FP32 sum of the KSPL partials; every C element written exactly once.
__global__ void __launch_bounds__(gemm_decode::RED_THREADS)
reduce_kernel(const float* __restrict__ P, float* __restrict__ C) {
    using namespace gemm_decode;
    const int idx = (blockIdx.x * RED_THREADS + threadIdx.x) * 4;
    const float* p = P + idx;
    float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 8
    for (int q = 0; q < KSPL; ++q) {
        const float4 v = *reinterpret_cast<const float4*>(p);
        s.x += v.x;
        s.y += v.y;
        s.z += v.z;
        s.w += v.w;
        p += N;
    }
    *reinterpret_cast<float4*>(C + idx) = s;
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_decode;
    // Split-K scratch (KSPL x N floats, 3.5 MiB).  Allocated once, fully overwritten by every
    // gemm_kernel launch, never read before being written, never reused for anything else.
    static float* gP = nullptr;
    if (gP == nullptr) cudaMalloc(reinterpret_cast<void**>(&gP),
                                 static_cast<std::size_t>(KSPL) * N * sizeof(float));

    gemm_kernel<<<dim3(NB, KSPL), THREADS, 0, stream>>>(A, B, gP);
    reduce_kernel<<<RED_BLOCKS, RED_THREADS, 0, stream>>>(gP, C);
}
