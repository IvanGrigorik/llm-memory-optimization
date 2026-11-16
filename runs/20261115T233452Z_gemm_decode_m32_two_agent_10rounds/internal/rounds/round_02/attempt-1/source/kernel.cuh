// Round 2: fixed-shape FP16 GEMM (M=32, N=28672, K=8192); B (448 MiB) is streamed from DRAM once.
// Retiled from 32x128/grid224 to 32x112/grid256 (2 blocks per SM): the worst-loaded SM now
// carries 224 C columns instead of 256 (+12.5% balance) and 14 warps/block give 28 warps/SM.
//   * Producer-consumer conflicts -> 4-stage cp.async pipeline with wait_group(2) keeps 2-3 K-tiles
//     in flight; all 448 threads issue exactly one 16-B cp.async.cg for the B tile per stage, so
//     the load phase is short and the tensor cores never wait on a synchronous global read.
//   * Missing reuse -> a block owns its N-slice for the whole K walk, so each B element is fetched
//     from DRAM exactly once; A (512 KiB) stays resident in the 96 MiB L2 and is shared by all
//     14 warps through shared memory (no re-fetch per warp).
//   * Padded shared strides (A: BK+8 halves = 80 B, B: BN+8 halves = 240 B) put the 8 ldmatrix
//     rows of each phase on 8 distinct 4-bank groups; the epilogue stages accumulators in shared
//     memory and writes C with float4 stores (112 floats = 448 B per row, 16-B aligned).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_decode {
constexpr int M = 32, N = 28672, K = 8192;  // the only shape this kernel must handle
constexpr int BM = 32;                      // all of M in one block
constexpr int BN = 112;                     // N tile -> 256 blocks (90% SM balance)
constexpr int BK = 32;                      // K tile per pipeline stage
constexpr int STAGES = 4;
constexpr int THREADS = 448;                // 14 warps: 2 along M (16 rows) x 7 along N (16 cols)
constexpr int BKP = BK + 8;                 // padded shared stride for A (halves, 80 B)
constexpr int BNP = BN + 8;                 // padded shared stride for B (halves, 240 B)
constexpr int CSN = BN + 4;                 // padded shared stride for the C staging tile (floats)
constexpr int NT = K / BK;                  // 256 K-tiles
constexpr int A_THREADS = BM * (BK / 8);    // 128 threads carry the A tile
constexpr int B_CHUNKS = BK / 8;            // 14 16-B chunks per B row

static_assert(M == BM && N % BN == 0 && K % BK == 0, "shape must match the tile");
static_assert((STAGES & (STAGES - 1)) == 0, "STAGES must be a power of two");
static_assert(BM * B_CHUNKS == THREADS, "one B chunk per thread");
static_assert(BM * (BN / 4) == 2 * THREADS, "epilogue is exactly two float4 per thread");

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
    const int wm = warp / 7, wn = warp % 7;  // warp tile: rows wm*16..+15, cols wn*16..+15
    const int bn = blockIdx.x * BN;

    // cp.async roles: every thread carries one 16-B chunk of the 32x112 B tile,
    // the first 128 threads additionally carry the 32x32 A tile.
    const int b_row = tid / B_CHUNKS, b_col = (tid % B_CHUNKS) * 8;
    const int a_row = tid >> 2, a_col = (tid & 3) * 8;
    const bool a_on = tid < A_THREADS;

    auto load_tile = [&](int kt, int slot) {
        const int k0 = kt * BK;
        cp_async16(&smem.pipe.Bs[slot][b_row][b_col],
                   B + static_cast<std::size_t>(k0 + b_row) * N + bn + b_col);
        if (a_on)
            cp_async16(&smem.pipe.As[slot][a_row][a_col],
                       A + static_cast<std::size_t>(a_row) * K + k0 + a_col);
        cp_commit();
    };

    for (int s = 0; s < STAGES - 1; ++s) load_tile(s, s);

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    for (int kt = 0; kt < NT; ++kt) {
        cp_wait_stages();   // K-tile kt has landed
        __syncthreads();    // ... and every warp finished reading slot (kt-1)%STAGES

        const int nkt = kt + STAGES - 1;
        if (nkt < NT) load_tile(nkt, nkt & (STAGES - 1));
        else cp_commit();   // keep the group count steady through the tail

        const int slot = kt & (STAGES - 1);
        #pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {
            wmma::load_matrix_sync(af, &smem.pipe.As[slot][wm * 16][kk * 16], BKP);
            wmma::load_matrix_sync(bf, &smem.pipe.Bs[slot][kk * 16][wn * 16], BNP);
            wmma::mma_sync(acc, af, bf, acc);
        }
    }

    cp_wait_all();
    __syncthreads();    // safe to reuse the pipeline buffers for the epilogue

    wmma::store_matrix_sync(&smem.Cs[wm * 16][wn * 16], acc, CSN, wmma::mem_row_major);
    __syncthreads();

    const float4* cs4 = reinterpret_cast<const float4*>(&smem.Cs[0][0]);
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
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
