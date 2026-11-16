// Round 9: fixed-shape FP16 GEMM (M=32, N=28672, K=8192); B (448 MiB) is streamed from DRAM
// exactly once. Built on round 8 (32x128 tile, 2 blocks/SM, BK=32, STAGES=4) with the selected
// strategy:
//   * Producer-consumer conflicts: halve the number of producer/consumer hand-offs again by
//     doubling BK 32 -> 64 (128 K-tiles instead of 256, i.e. 128 wait_group+barrier round trips)
//     while keeping the same 44032 B of shared memory, so 2 blocks/SM (224 blocks, 16 warps/SM)
//     still fit. STAGES=2 with a single 64-K tile in flight per block doubles the bytes each
//     block keeps outstanding (32 KB of B instead of 24 KB) and the refill of tile kt+1 is issued
//     right after the barrier that frees its slot, so the copy overlaps the whole mma of tile kt;
//     steady-state wait is cp.async.wait_group(STAGES-2 = 0). Each thread issues 4 B chunks and 1
//     A chunk per stage (5 x 16 B cp.async.cg).
// Padded shared strides (A 72 halves = 144 B, B 136 halves = 272 B) keep every ldmatrix phase
// conflict-free (row*4 words mod 32 gives 8 distinct 4-bank groups); the epilogue stays a
// shared-staged 512-B-per-warp float4 store.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_decode {
constexpr int M = 32, N = 28672, K = 8192;   // the only shape this kernel must handle
constexpr int BM = 32;                       // all of M in one block
constexpr int BN = 128;                      // N tile -> 224 blocks, 2 blocks/SM
constexpr int BK = 64;                       // K tile per stage (four mma k-steps)
constexpr int STAGES = 2;                    // one 64-K tile (32 KB of B) in flight per block
constexpr int THREADS = 256;                 // 8 warps: 2 along M (16 rows) x 4 along N (32 cols)
constexpr int BKP = BK + 8;                  // padded shared stride for A (halves, 144 B)
constexpr int BNP = BN + 8;                  // padded shared stride for B (halves, 272 B)
constexpr int CSN = BN + 4;                  // padded shared stride for the C staging tile (floats)
constexpr int NT = K / BK;                   // 128 K-tiles
constexpr int A_CHUNKS = BM * (BK / 8);      // 256 16-B chunks carry the 32x64 A tile
constexpr int B_CHUNKS = BK * (BN / 8);      // 1024 16-B chunks carry the 64x128 B tile
constexpr int B_PER_THREAD = B_CHUNKS / THREADS;    // 4
constexpr int C4 = BM * (BN / 4);            // 1024 float4 stores for the whole C tile
constexpr int C4_PER_THREAD = C4 / THREADS;  // 4

static_assert(M == BM && N % BN == 0 && K % BK == 0, "shape must match the tile");
static_assert(BK % 16 == 0 && STAGES >= 2, "BK must be a multiple of the mma k-step");
static_assert(B_CHUNKS == THREADS * B_PER_THREAD, "B tile splits evenly over the block");
static_assert(A_CHUNKS == THREADS, "one A chunk per thread per stage");
static_assert(C4 == C4_PER_THREAD * THREADS, "epilogue splits evenly over the block");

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
constexpr int SHMEM_BYTES = sizeof(Shared);  // 44032 B -> 2 blocks/SM, static shared
static_assert(SHMEM_BYTES <= 49152, "shared budget");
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

    // cp.async roles: 16 threads cover one whole 256-B B row (4 rows per thread over the
    // 64-row tile); all 256 threads carry the A tile, 8 threads (128 B) per row.
    const int b_row0 = tid >> 4, b_col = (tid & 15) * 8;
    const int a_row = tid >> 3, a_col = (tid & 7) * 8;

    auto load_tile = [&](int kt, int slot) {
        const int k0 = kt * BK;
        #pragma unroll
        for (int p = 0; p < B_PER_THREAD; ++p) {
            const int r = b_row0 + 16 * p;
            cp_async16(&smem.pipe.Bs[slot][r][b_col],
                       B + static_cast<std::size_t>(k0 + r) * N + bn + b_col);
        }
        cp_async16(&smem.pipe.As[slot][a_row][a_col],
                   A + static_cast<std::size_t>(a_row) * K + k0 + a_col);
        cp_commit();
    };

    for (int s = 0; s < STAGES - 1; ++s) load_tile(s, s);  // 1 tile in flight before the loop

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf0, bf1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

    int slot = 0, wslot = STAGES - 1;
    for (int kt = 0; kt < NT; ++kt) {
        cp_wait_stages();   // at most 0 groups pending -> this thread's K-tile kt has landed
        __syncthreads();    // ... every warp sees it and is done with the slot we refill

        const int nkt = kt + STAGES - 1;
        if (nkt < NT) load_tile(nkt, wslot);
        else cp_commit();   // keep the group count steady through the tail

        #pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {
            wmma::load_matrix_sync(af, &smem.pipe.As[slot][wm * 16][kk * 16], BKP);
            wmma::load_matrix_sync(bf0, &smem.pipe.Bs[slot][kk * 16][wn * 32], BNP);
            wmma::load_matrix_sync(bf1, &smem.pipe.Bs[slot][kk * 16][wn * 32 + 16], BNP);
            wmma::mma_sync(acc0, af, bf0, acc0);
            wmma::mma_sync(acc1, af, bf1, acc1);
        }

        if (++slot == STAGES) slot = 0;
        if (++wslot == STAGES) wslot = 0;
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
