// Round 7: builds on round 3 (BM=32, BN=128, BK=16, 8-stage cp.async pipeline, wait_group(6),
// padded shared strides, float4 epilogue). Two changes, both aimed at the load side:
//   * Exposed load latency -> occupancy: THREADS 256 -> 512, i.e. 16 warps of 16x16 instead of
//     8 warps of 16x32, so a 2-block/SM launch now runs ~25 warps/SM instead of ~12.6 (52% vs 33%
//     of the 48-warp cap) with the same 47104 B of shared memory and the same 7 K-tiles (35 KB)
//     in flight per block. More independent warps issue/absorb the cp.async stream and hide the
//     ldmatrix->mma latency, which is the only thing the 8-warp version could not do.
//   * Producer-consumer conflicts -> balanced producers: one warp carries one whole 256-B B row
//     (16 lanes x 16 B, contiguous), and the 64 A chunks ride on lanes 16-31 of warps 0-3, so
//     every thread issues at most one 16-B cp.async per stage and no warp is the straggler at the
//     block barrier (round 3 put B + A on warps 0-1).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_decode {
constexpr int M = 32, N = 28672, K = 8192;   // the only shape this kernel must handle
constexpr int BM = 32;                       // all of M in one block
constexpr int BN = 128;                      // N tile -> 224 blocks, 2 blocks/SM
constexpr int BK = 16;                       // K tile per pipeline stage (one mma k-step)
constexpr int STAGES = 8;                    // 7 K-tiles in flight per block
constexpr int THREADS = 512;                 // 16 warps: 2 along M (16 rows) x 8 along N (16 cols)
constexpr int WARPS = THREADS / 32;
constexpr int BKP = BK + 8;                  // padded shared stride for A (halves, 48 B)
constexpr int BNP = BN + 8;                  // padded shared stride for B (halves, 272 B)
constexpr int CSN = BN + 4;                  // padded shared stride for the C staging tile (floats)
constexpr int NT = K / BK;                   // 512 K-tiles
constexpr int A_CHUNKS = BM * (BK / 8);      // 64 16-B chunks carry the A tile
constexpr int B_CHUNKS = BK * (BN / 8);      // 256 16-B chunks carry the B tile
constexpr int C4 = BM * (BN / 4);            // 1024 float4 stores for the whole C tile
constexpr int C4_PER_THREAD = C4 / THREADS;  // 2

static_assert(M == BM && N % BN == 0 && K % BK == 0, "shape must match the tile");
static_assert((STAGES & (STAGES - 1)) == 0, "STAGES must be a power of two");
static_assert(WARPS == BK, "one warp per B row");
static_assert(B_CHUNKS == WARPS * 16, "16 lanes x 16 B carry one B row per warp");
static_assert(A_CHUNKS == 64, "A tile fits on the spare lanes of warps 0-3");
static_assert((BM / 16) * (BN / 16) == WARPS, "16x16 warp tiles must tile the block tile");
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
constexpr int SHMEM_BYTES = sizeof(Shared);  // 47104 B -> 2 blocks/SM
static_assert(SHMEM_BYTES <= 49152, "fits the static shared limit");
}  // namespace gemm_decode

__global__ void __launch_bounds__(gemm_decode::THREADS, 2)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_decode;
    __shared__ __align__(32) Shared smem;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 3, wn = warp & 7;  // warp tile: rows wm*16..+15, cols wn*16..+15
    const int bn = blockIdx.x * BN;

    // cp.async roles: warp w owns B row w (16 lanes x 16 B = 256 contiguous bytes);
    // the 32x16 A tile rides on lanes 16-31 of warps 0-3 (64 chunks). One chunk per thread.
    const bool b_on = lane < 16;
    const int b_row = warp, b_col = lane * 8;
    const int a_idx = warp * 16 + (lane - 16);
    const bool a_on = !b_on && warp < 4;
    const int a_row = a_idx >> 1, a_col = (a_idx & 1) * 8;

    auto load_tile = [&](int kt, int slot) {
        const int k0 = kt * BK;
        if (b_on)
            cp_async16(&smem.pipe.Bs[slot][b_row][b_col],
                       B + static_cast<std::size_t>(k0 + b_row) * N + bn + b_col);
        else if (a_on)
            cp_async16(&smem.pipe.As[slot][a_row][a_col],
                       A + static_cast<std::size_t>(a_row) * K + k0 + a_col);
        cp_commit();
    };

    for (int s = 0; s < STAGES - 1; ++s) load_tile(s, s);  // 7 tiles in flight before the loop

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    for (int kt = 0; kt < NT; ++kt) {
        cp_wait_stages();   // at most 6 groups pending -> this thread's K-tile kt has landed
        __syncthreads();    // ... every warp sees the tile and is done with slot (kt-1)%STAGES

        const int nkt = kt + STAGES - 1;
        if (nkt < NT) load_tile(nkt, nkt & (STAGES - 1));
        else cp_commit();   // keep the group count steady through the tail

        const int slot = kt & (STAGES - 1);
        wmma::load_matrix_sync(af, &smem.pipe.As[slot][wm * 16][0], BKP);
        wmma::load_matrix_sync(bf, &smem.pipe.Bs[slot][0][wn * 16], BNP);
        wmma::mma_sync(acc, af, bf, acc);
    }

    cp_wait_all();
    __syncthreads();    // safe to reuse the pipeline buffers for the epilogue

    wmma::store_matrix_sync(&smem.Cs[wm * 16][wn * 16], acc, CSN, wmma::mem_row_major);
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
