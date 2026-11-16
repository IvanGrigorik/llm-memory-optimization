// Round 6: fixed-shape FP16 GEMM (M=32, N=28672, K=8192); B (448 MiB) is streamed from DRAM
// exactly once. Built on round 3's proven structure (BK=16 cp.async pipeline, padded shared
// strides, float4 epilogue) with two changes:
//   * Missing reuse -> wider C tile: BN 128 -> 256 (112 blocks, one per SM). Each block now reads
//     512 contiguous bytes per B row instead of 256 (one whole warp = one whole row per
//     cp.async), the number of blocks that re-read A drops from 224 to 112 (A is the only reused
//     operand; B is touched once), and each warp reuses its A fragment for two mma's.
//   * Producer-consumer conflicts -> deeper pipeline: the larger per-block shared budget of a
//     1-block/SM launch buys STAGES=10 (99840 B dynamic shared), i.e. 9 K-tiles (90 KB) in
//     flight instead of 7 (41 KB). Steady-state wait is cp.async.wait_group(STAGES-2 = 8) and the
//     refill of tile kt+9 goes into the slot freed by the barrier; slot counters wrap with a
//     compare instead of a modulo so the loop has no integer division.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_decode {
constexpr int M = 32, N = 28672, K = 8192;   // the only shape this kernel must handle
constexpr int BM = 32;                       // all of M in one block
constexpr int BN = 256;                      // N tile -> 112 blocks, 1 block/SM
constexpr int BK = 16;                       // K tile per pipeline stage (one mma k-step)
constexpr int STAGES = 10;                   // 9 K-tiles (90 KB) in flight per block
constexpr int THREADS = 512;                 // 16 warps: 2 along M (16 rows) x 8 along N (32 cols)
constexpr int BKP = BK + 8;                  // padded shared stride for A (halves, 48 B)
constexpr int BNP = BN + 8;                  // padded shared stride for B (halves, 528 B)
constexpr int CSN = BN + 4;                  // padded shared stride for the C staging tile (floats)
constexpr int NT = K / BK;                   // 512 K-tiles
constexpr int A_CHUNKS = BM * (BK / 8);      // 64 16-B chunks carry the A tile
constexpr int B_CHUNKS = BK * (BN / 8);      // 512 16-B chunks carry the B tile (one per thread)
constexpr int C4 = BM * (BN / 4);            // 2048 float4 stores for the whole C tile
constexpr int C4_PER_THREAD = C4 / THREADS;  // 4

static_assert(M == BM && N % BN == 0 && K % BK == 0, "shape must match the tile");
static_assert(B_CHUNKS == THREADS, "one B chunk per thread per stage");
static_assert(A_CHUNKS <= THREADS, "A tile must fit in one block");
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
constexpr int SHMEM_BYTES = sizeof(Shared);  // 99840 B: fits the 101376 B opt-in cap
static_assert(SHMEM_BYTES <= 101376, "shared budget");
}  // namespace gemm_decode

__global__ void __launch_bounds__(gemm_decode::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_decode;
    extern __shared__ __align__(32) unsigned char smem_raw[];
    Shared& smem = *reinterpret_cast<Shared*>(smem_raw);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = warp >> 3, wn = warp & 7;  // warp tile: rows wm*16..+15, cols wn*32..+31
    const int bn = blockIdx.x * BN;

    // cp.async roles: one warp carries one whole 512-B B row (32 x 16 B);
    // threads 0-63 additionally carry the 32x16 A tile (2 chunks per row).
    const int b_row = tid >> 5, b_col = (tid & 31) * 8;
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

    for (int s = 0; s < STAGES - 1; ++s) load_tile(s, s);  // 9 tiles in flight before the loop

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf0, bf1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

    int slot = 0, wslot = STAGES - 1;
    for (int kt = 0; kt < NT; ++kt) {
        cp_wait_stages();   // at most 8 groups pending -> this thread's K-tile kt has landed
        __syncthreads();    // ... every warp sees the whole tile and is done with the slot we refill

        const int nkt = kt + STAGES - 1;
        if (nkt < NT) load_tile(nkt, wslot);
        else cp_commit();   // keep the group count steady through the tail

        wmma::load_matrix_sync(af, &smem.pipe.As[slot][wm * 16][0], BKP);
        wmma::load_matrix_sync(bf0, &smem.pipe.Bs[slot][0][wn * 32], BNP);
        wmma::load_matrix_sync(bf1, &smem.pipe.Bs[slot][0][wn * 32 + 16], BNP);
        wmma::mma_sync(acc0, af, bf0, acc0);
        wmma::mma_sync(acc1, af, bf1, acc1);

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
    static bool attr_done = false;
    if (!attr_done) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SHMEM_BYTES);
        attr_done = true;
    }
    gemm_kernel<<<dim3(N / BN), THREADS, SHMEM_BYTES, stream>>>(A, B, C);
}
