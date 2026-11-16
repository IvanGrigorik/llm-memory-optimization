// Round 5: builds on round 3 (32x128 C tile, grid 224, 256 threads, BK=16, deep cp.async
// pipeline, padded shared strides, float4 epilogue).
//   * Producer-consumer conflicts -> the A tile stops paying shared-memory padding (BKP = BK),
//     so the freed budget buys a 9th pipeline stage (48384 B/block, still 2 blocks/SM): eight
//     K-tiles of B are in flight per block instead of seven (43 KB vs 41 KB) and the
//     steady-state wait becomes cp.async.wait_group(STAGES-2 = 7). Stage indexing uses % STAGES
//     because 9 is not a power of two (the round-3 mask trick no longer applies).
//     Refill accounting: tile kt+8 lands in slot (kt-1)%9, freed by the iteration-kt barrier.
//   * Uncoalesced access -> kept the sector-perfect load layout (one 16-B cp.async.cg per
//     thread, threadIdx.x walking the contiguous n / k dimension: 16 threads per B row = 256 B,
//     2 threads per A row = 32 B, all 16-B aligned) and the coalesced float4 C stores; the only
//     layout change is the unpadded A row stride, whose ldmatrix phases now share 4-bank groups
//     2-way - free here, since shared traffic is ~7% of peak.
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
constexpr int STAGES = 9;                   // 8 K-tiles in flight per block
constexpr int THREADS = 256;                // 8 warps: 2 along M (16 rows) x 4 along N (32 cols)
constexpr int BKP = BK;                     // A rows unpadded (32 B stride)
constexpr int BNP = BN + 8;                 // B rows padded (272 B) -> conflict-free ldmatrix
constexpr int CSN = BN + 4;                 // padded shared stride for the C staging tile (floats)
constexpr int NT = K / BK;                  // 512 K-tiles
constexpr int A_CHUNKS = BM * (BK / 8);     // 64 16-B chunks carry the A tile
constexpr int B_CHUNKS = BK * (BN / 8);     // 256 16-B chunks carry the B tile
constexpr int C4 = BM * (BN / 4);           // 1024 float4 stores for the whole C tile
constexpr int C4_PER_THREAD = C4 / THREADS; // 4

static_assert(M == BM && N % BN == 0 && K % BK == 0, "shape must match the tile");
static_assert(B_CHUNKS == THREADS, "one B chunk per thread per stage");
static_assert(A_CHUNKS <= THREADS, "A tile must fit in one block");
static_assert(C4 == C4_PER_THREAD * THREADS, "epilogue splits evenly over the block");
static_assert(STAGES * (BM * BKP + BK * BNP) * 2 <= 49152, "shared budget for 2 blocks/SM");

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src));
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

    // cp.async roles: every thread carries one 16-B chunk of the 16x128 B tile,
    // threads 0-63 additionally carry the 32x16 A tile (2 chunks per row).
    const int b_row = tid >> 4, b_col = (tid & 15) * 8;
    const int a_row = tid >> 1, a_col = (tid & 1) * 8;
    const bool a_on = tid < A_CHUNKS;

    auto load_tile = [&](int kt, int slot) {
        const int k0 = kt * BK;
        cp_async16(&smem.pipe.Bs[slot][b_row][b_col],
                   B + static_cast<std::size_t>(k0 + b_row) * N + bn + b_col);
        if (a_on)
            cp_async16(&smem.pipe.As[slot][a_row][a_col],
                       A + static_cast<std::size_t>(a_row) * K + k0 + a_col);
        cp_commit();
    };

    for (int s = 0; s < STAGES - 1; ++s) load_tile(s, s);  // 8 tiles in flight before the loop

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf0, bf1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

    for (int kt = 0; kt < NT; ++kt) {
        cp_wait_stages();   // at most 7 groups pending -> this thread's K-tile kt has landed
        __syncthreads();    // ... every warp sees the whole tile and is done with slot (kt-1)%9

        const int nkt = kt + STAGES - 1;   // kt + 8
        if (nkt < NT) load_tile(nkt, nkt % STAGES);
        else cp_commit();   // keep the group count steady through the tail

        const int slot = kt % STAGES;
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
