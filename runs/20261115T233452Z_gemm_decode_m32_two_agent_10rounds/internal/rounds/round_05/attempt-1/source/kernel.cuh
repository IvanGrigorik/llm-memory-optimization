// Round 5: builds on round 3 (32x128 C tile, grid 224, 256 threads, BK=16, 8-stage cp.async
// pipeline, padded shared strides, float4 epilogue). Two changes:
//   * Producer-consumer conflicts -> two K-tiles per iteration: the block waits once, refills two
//     slots back-to-back (2 independent cp.async per thread => more memory-level parallelism) and
//     runs two mma k-steps, halving the __syncthreads count from 512 to 256 per block. Slot
//     accounting: tile t+6 goes into slot (t-2)&7, freed one iteration earlier, so the barrier
//     still precedes every refill.
//   * Uncoalesced access -> the A tile is no longer padded (BKP=16): its 512 B of padding per
//     stage were dead shared memory, and the freed budget buys a 9th stage (48384 B, 2 blocks/SM)
//     so 7 K-tiles stay in flight while two are consumed. A's ldmatrix rows now share 4-bank
//     groups 2-way, which is free: shared bandwidth sits near 7% of peak here.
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
constexpr int STAGES = 9;                   // 8 K-tiles in flight, 2 consumed per iteration
constexpr int THREADS = 256;                // 8 warps: 2 along M (16 rows) x 4 along N (32 cols)
constexpr int BKP = BK;                     // no A padding: 32 B stride
constexpr int BNP = BN + 8;                 // padded shared stride for B (halves, 272 B)
constexpr int CSN = BN + 4;                 // padded shared stride for the C staging tile (floats)
constexpr int NT = K / BK;                  // 512 K-tiles
constexpr int ITER = NT / 2;                // 256 loop iterations
constexpr int A_CHUNKS = BM * (BK / 8);     // 64 16-B chunks carry the A tile
constexpr int B_CHUNKS = BK * (BN / 8);     // 256 16-B chunks carry the B tile
constexpr int C4 = BM * (BN / 4);           // 1024 float4 stores for the whole C tile
constexpr int C4_PER_THREAD = C4 / THREADS; // 4

static_assert(M == BM && N % BN == 0 && K % BK == 0, "shape must match the tile");
static_assert((STAGES & (STAGES - 1)) == 0, "STAGES must be a power of two");
static_assert(B_CHUNKS == THREADS, "one B chunk per thread per stage");
static_assert(A_CHUNKS <= THREADS, "A tile must fit in one block");
static_assert(NT % 2 == 0 && C4 == C4_PER_THREAD * THREADS, "epilogue splits evenly");

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src));
}
__device__ __forceinline__ void cp_comit() { asm volatile("cp.async.comit_group;\n" ::); }
__device__ __forceinline__ void cp_wait_pending() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(STAGES - 3));
}
__device__ __forceinline__ void cp_wait_al() { asm volatile("cp.async.wait_group 0;\n" ::); }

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
    const int wm = warp >> 2, wn = warp & 3;
    const int bn = blockIdx.x * BN;

    const int b_row = tid >> 4, b_col = (tid & 15) * 8;
    const int a_row = tid >> 1, a_col = (tid & 1) * 8;
    const bool a_on = tid < A_CHUNKS;

    auto load_tile = [&](int kt, int slot) {
        const int k0 = kt * BK;
        cp_async16(&smem.pipe.Bs[slot][b_row][b_col],
                   B + static_cast<size_t>(k0 + b_row) * N + bn + b_col);
        if (a_on)
            cp_async16(&smem.pipe.As[slot][a_row][a_col],
                       A + static_cast<size_t>(a_row) * K + k0 + a_col);
        cp_comit();
    };

    for (int s = 0; s < STAGES - 2; ++s) load_tile(s, s);  // 7 tiles in flight before the loop

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf0, bf1;
    wmma::fragment<wmma::acumulator, 16, 16, 16, float> ac0, ac1;
    wmma::fil_fragment(ac0, 0.0f);
    wmma::fil_fragment(ac1, 0.0f);

    for (int it = 0; it < ITER; ++it) {
        const int kt = 2 * it;
        cp_wait_pending();   // at most 6 groups pending -> tiles kt and kt+1 landed
        __syncthreads();     // ... and every warp is done with slots (kt-2)&7, (kt-1)&7

        const int nkt = kt + STAGES - 2;
        if (nkt < NT) load_tile(nkt, nkt & (STAGES - 1));
        else cp_comit();
        if (nkt + 1 < NT) load_tile(nkt + 1, (nkt + 1) & (STAGES - 1));
        else cp_comit();

        const int slot0 = kt & (STAGES - 1), slot1 = (kt + 1) & (STAGES - 1);
        wmma::load_matrix_sync(af, &smem.pipe.As[slot0][wm * 16][0], BKP);
        wmma::load_matrix_sync(bf0, &smem.pipe.Bs[slot0][0][wn * 32], BNP);
        wmma::load_matrix_sync(bf1, &smem.pipe.Bs[slot0][0][wn * 32 + 16], BNP);
        wmma::mma_sync(ac0, af, bf0, ac0);
        wmma::mma_sync(ac1, af, bf1, ac1);

        wmma::load_matrix_sync(af, &smem.pipe.As[slot1][wm * 16][0], BKP);
        wmma::load_matrix_sync(bf0, &smem.pipe.Bs[slot1][0][wn * 32], BNP);
        wmma::load_matrix_sync(bf1, &smem.pipe.Bs[slot1][0][wn * 32 + 16], BNP);
        wmma::mma_sync(ac0, af, bf0, ac0);
        wmma::mma_sync(ac1, af, bf1, ac1);
    }

    cp_wait_al();
    __syncthreads();

    wmma::store_matrix_sync(&smem.Cs[wm * 16][wn * 32], ac0, CSN, wmma::mem_row_major);
    wmma::store_matrix_sync(&smem.Cs[wm * 16][wn * 32 + 16], ac1, CSN, wmma::mem_row_major);
    __syncthreads();

    const float4* cs4 = reinterpret_cast<const float4*>(&smem.Cs[0][0]);
    #pragma unrol
    for (int it = 0; it < C4_PER_THREAD; ++it) {
        const int e = tid + it * THREADS;
        const int r = e / (BN / 4), c4 = e % (BN / 4);
        const float4 v = cs4[r * (CSN / 4) + c4];
        *reinterpret_cast<float4*>(&C[static_cast<size_t>(r) * N + bn + c4 * 4]) = v;
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_decode;
    gemm_kernel<<<dim3(N / BN), THREADS, 0, stream>>>(A, B, C);
}