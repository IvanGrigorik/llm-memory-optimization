// Round 4: builds on round 3 (32x128 C tile, grid 224, 256 threads, BK=16, 8-stage cp.async
// pipeline, padded shared strides, float4 epilogue).
//   * Missing reuse -> A (512 KB) is re-read by all 224 blocks, so its cp.async now carries an
//     evict_last L2 policy and B's carries evict_first: the 448 MiB stream of B can no longer
//     flush A out of the 96 MB L2 (up to ~112 MiB of redundant A DRAM reads removed). The hint
//     rides on the cp.async instruction (createpolicy + L2::cache_hint); stream state is untouched.
//   * Producer-consumer -> kept the deep pipeline (7 K-tiles of B in flight, wait_group(STAGES-2))
//     and the ordering wait -> __syncthreads -> refill. (Issuing the refill before the wait is
//     wrong: cp.async.wait_group only covers a thread's own groups, so the block barrier has to
//     follow it or other warps can read shared rows that have not landed yet.)
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_decode {
constexpr int M = 32, N = 28672, K = 8192;  // the only shape this kernel must handle
constexpr int BM = 32;                      // all of M in one block
constexpr int BN = 128;                     // N tile -> 224 blocks
constexpr int BK = 16;                      // K tile per pipeline stage (one mma k-step)
constexpr int STAGES = 8;                   // 7 K-tiles in flight per block
constexpr int THREADS = 256;                // 8 warps: 2 along M (16 rows) x 4 along N (32 cols)
constexpr int BKP = BK + 8;                 // padded shared stride for A (halves, 48 B)
constexpr int BNP = BN + 8;                 // padded shared stride for B (halves, 272 B)
constexpr int CSN = BN + 4;                 // padded shared stride for the C staging tile (floats)
constexpr int NT = K / BK;                  // 512 K-tiles
constexpr int A_CHUNKS = BM * (BK / 8);     // 64 16-B chunks carry the A tile
constexpr int B_CHUNKS = BK * (BN / 8);     // 256 16-B chunks carry the B tile
constexpr int C4 = BM * (BN / 4);           // 1024 float4 stores for the whole C tile
constexpr int C4_PER_THREAD = C4 / THREADS; // 4

static_assert(M == BM && N % BN == 0 && K % BK == 0, "shape must match the tile");
static_assert((STAGES & (STAGES - 1)) == 0, "STAGES must be a power of two");
static_assert(B_CHUNKS == THREADS, "one B chunk per thread per stage");
static_assert(A_CHUNKS <= THREADS, "A tile must fit in one block");
static_assert(C4 == C4_PER_THREAD * THREADS, "epilogue splits evenly over the block");

// L2 residency hints: A is reused by every block, B is touched exactly once.
__device__ __forceinline__ unsigned long long l2_keep() {
    unsigned long long p;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return p;
}
__device__ __forceinline__ unsigned long long l2_stream() {
    unsigned long long p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src, unsigned long long pol) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(s),
                 "l"(src), "l"(pol));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait_stages() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(STAGES - 2));
}
__device__ __forceinline__ void cp_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }

struct Pipe {
    __half As[STAGES][BM][BKP];
    __half Bs[STAGES][BK][BNP];
};
union Shared {
    Pipe pipe;
    float Cs[BM][CSN];
};
}  // namespace gemm_decode

__global__ void __launch_bounds__(gemm_decode::THREADS, 2)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_decode;
    __shared__ __align__(32) Shared smem;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;  // warp tile: rows wm*16..+15, cols wn*32..+31
    const int bn = blockIdx.x * BN;

    const unsigned long long pol_a = l2_keep();    // A: keep resident in L2 across all blocks
    const unsigned long long pol_b = l2_stream();  // B: pure stream, do not retain

    // cp.async roles: every thread carries one 16-B chunk of the 16x128 B tile,
    // threads 0-63 additionally carry the 32x16 A tile (2 chunks per row).
    const int b_row = tid >> 4, b_col = (tid & 15) * 8;
    const int a_row = tid >> 1, a_col = (tid & 1) * 8;
    const bool a_on = tid < A_CHUNKS;

    auto load_tile = [&](int kt, int slot) {
        const int k0 = kt * BK;
        cp_async16(&smem.pipe.Bs[slot][b_row][b_col],
                   B + static_cast<std::size_t>(k0 + b_row) * N + bn + b_col, pol_b);
        if (a_on)
            cp_async16(&smem.pipe.As[slot][a_row][a_col],
                       A + static_cast<std::size_t>(a_row) * K + k0 + a_col, pol_a);
        cp_commit();
    };

    for (int s = 0; s < STAGES - 1; ++s) load_tile(s, s);  // 7 tiles in flight before the loop

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf0, bf1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

    for (int kt = 0; kt < NT; ++kt) {
        cp_wait_stages();   // at most 6 groups pending -> this thread's K-tile kt has landed
        __syncthreads();    // ... every warp sees the whole tile and is done with slot (kt-1)%STAGES

        const int nkt = kt + STAGES - 1;
        if (nkt < NT) load_tile(nkt, nkt & (STAGES - 1));
        else cp_commit();   // keep the group count steady through the tail

        const int slot = kt & (STAGES - 1);
        wmma::load_matrix_sync(af, &smem.pipe.As[slot][wm * 16][0], BKP);
        wmma::load_matrix_sync(bf0, &smem.pipe.Bs[slot][0][wn * 32], BNP);
        wmma::load_matrix_sync(bf1, &smem.pipe.Bs[slot][0][wn * 32 + 16], BNP);
        wmma::mma_sync(acc0, af, bf0, acc0);
        wmma::mma_sync(acc1, af, bf1, acc1);
    }

    cp_wait_all();
    __syncthreads();    // safe to reuse the pipeline buffers for the epilogue

    wmma::store_matrix_sync(&smem.Cs[wm * 16][wn * 32], acc0, CSN, wmma::mem_row_major);
    wmma::store_matrix_sync(&smem.Cs[wm * 16][wn * 32 + 16], acc1, CSN, wmma::mem_row_major);
    __syncthreads();

    const float4* cs4 = reinterpret_cast<const float4*>(&smem.Cs[0][0]);
    #pragma unroll
    for (int it = 0; it < C4_PER_THREAD; ++it) {
        const int e = tid + it * THREADS;
        const int r = e / (BN / 4), c4 = e % (BN / 4);
        const float4 v = cs4[r * (CSN / 4) + c4];
        *reinterpret_cast<float4*>(&C[static_cast<std::size_t>(r) * N + bn + c4 * 4]) = v;
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_decode;
    gemm_kernel<<<dim3(N / BN), THREADS, 0, stream>>>(A, B, C);
}
