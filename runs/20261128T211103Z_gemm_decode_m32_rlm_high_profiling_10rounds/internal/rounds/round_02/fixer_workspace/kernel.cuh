// FP16 x FP16 -> FP32 GEMM for the fixed decode shape M=32, N=28672, K=8192. Only file editable.
// Round 2, built on round 1's 4-stage cp.async pipeline. The kernel is ~96% DRAM time
// (448 MiB of B streamed once), so the goal is to keep the memory pipe always full:
//  * Producer-consumer conflicts: the next k-tile's cp.async is now issued *before* the MMA
//    sequence of the current tile (right after the barrier that frees its buffer), so
//    STAGES-1 = 3 tiles stay in flight during compute instead of 2. The block also grew from
//    8 to 16 warps (2 blocks/SM -> 32 warps/SM), doubling the number of independent streams
//    that can issue loads and breaking the long ldmatrix->mma dependency chains.
//  * Bank conflicts: ldmatrix padding kept (A_LD = BK+8 = 40, B_LD = BN+8 = 136 halves, both
//    16 B aligned and conflict free for ldmatrix and cp.async stores). The epilogue now stages
//    the whole 32 x BN tile with a BN+4 = 132 float stride, which makes wmma::store_matrix_sync
//    hit the optimal 2 wavefronts instead of the 8-way conflict a 32-float stride produced.
//  * Uncoalesced access: one 16 B cp.async.cg per thread per stage (exactly one B chunk each),
//    and the epilogue writes one complete 512 B C row per warp store (lane*float4).
// BM=32 (all M rows in one block), BN=128, BK=32, 16 warps in a 2x8 layout, 2 blocks/SM.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_opt {
constexpr int M = 32, N = 28672, K = 8192;  // the only shape this kernel handles
constexpr int BM = 32;                      // all M rows live in a single block
constexpr int BN = 128;                     // C columns per block -> 224 blocks, all resident
constexpr int BK = 32;                      // k elements per pipeline stage
constexpr int STAGES = 4;
constexpr int NWARPS = 16;                  // 2 (m) x 8 (n), each warp owns 16x16 of C
constexpr int THREADS = NWARPS * 32;
constexpr int PAD = 8;                      // half elements of row padding -> conflict-free ldmatrix
constexpr int A_LD = BK + PAD;              // 40 halves = 80 B (multiple of 16 B)
constexpr int B_LD = BN + PAD;              // 136 halves = 272 B (multiple of 16 B)
constexpr int C_LD = BN + 4;                // 132 floats = 528 B: 2-wavefront accumulator stores
constexpr int B_CHUNKS = BK * BN / 8;       // 16 B chunks per B stage
constexpr int A_CHUNKS = BM * BK / 8;       // 16 B chunks per A stage
constexpr int K_ITERS = K / BK;
static_assert(N % BN == 0 && K % BK == 0 && BM == M, "shape must match the tile");
static_assert(B_CHUNKS == THREADS && A_CHUNKS <= THREADS, "one 16 B B chunk per thread");
static_assert(BM % NWARPS == 0 && (C_LD & 3) == 0, "epilogue row split / float4 stride");

struct Pipeline {
    __half As[STAGES][BM][A_LD];
    __half Bs[STAGES][BK][B_LD];
};
union SharedStorage {
    Pipeline pipe;
    float Cs[BM][C_LD];  // epilogue staging for the whole C tile, aliases the pipeline buffers
};

__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(d), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int NG>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(NG));
}

// Stage one k-tile of A (32 x BK) and B (BK x BN) into shared memory with 16 B async copies.
// Warp w covers two whole B rows (256 B each) -> perfectly coalesced; threads 0..127 add A.
__device__ __forceinline__ void load_stage(SharedStorage& sm, int stage, int k0, const __half* __restrict__ A,
                                          const __half* __restrict__ B, int bn, int tid) {
    constexpr int BC = BN / 8;  // 16 B chunks per B row
    constexpr int AC = BK / 8;  // 16 B chunks per A row
    {
        const int r = tid / BC;
        const int cc = tid - r * BC;
        cp_async16(&sm.pipe.Bs[stage][r][cc * 8], B + static_cast<std::size_t>(k0 + r) * N + bn + cc * 8);
    }
    if (tid < A_CHUNKS) {
        const int m = tid / AC;
        const int cc = tid - m * AC;
        cp_async16(&sm.pipe.As[stage][m][cc * 8], A + static_cast<std::size_t>(m) * K + k0 + cc * 8);
    }
}
}  // namespace gemm_opt

// C[M,N] = A[M,K] * B[K,N], all row-major.
__global__ void __launch_bounds__(gemm_opt::THREADS, 2)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_opt;
    __shared__ __align__(32) SharedStorage sm;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 3;  // 0..1 -> C rows wm*16
    const int wn = warp & 7;   // 0..7  -> C cols wn*16
    const int bn = blockIdx.x * BN;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {  // prologue: fill all but one stage
        load_stage(sm, s, s * BK, A, B, bn, tid);
        cp_commit();
    }

    int stage = 0;
    for (int kb = 0; kb < K_ITERS; ++kb) {
        cp_wait<STAGES - 2>();  // the oldest in-flight stage has landed
        __syncthreads();        // every warp is done reading the stage refilled below
        // Refill the just-freed buffer before computing, so 3 tiles stay in flight.
        int pf = stage + (STAGES - 1);
        if (pf >= STAGES) pf -= STAGES;
        const int nk = kb + (STAGES - 1);
        if (nk < K_ITERS) load_stage(sm, pf, nk * BK, A, B, bn, tid);
        cp_commit();

#pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks) {
            wmma::load_matrix_sync(fa, &sm.pipe.As[stage][wm * 16][ks * 16], A_LD);
            wmma::load_matrix_sync(fb, &sm.pipe.Bs[stage][ks * 16][wn * 16], B_LD);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        if (++stage == STAGES) stage = 0;
    }

    cp_wait<0>();     // drain the trailing (empty) groups
    __syncthreads();  // pipeline buffers are done; they are reused as the C staging tile
    wmma::store_matrix_sync(&sm.Cs[wm * 16][wn * 16], acc, C_LD, wmma::mem_row_major);
    __syncthreads();
    // Each warp writes BM/NWARPS = 2 complete C rows: 32 lanes x float4 = 512 B, fully coalesced.
#pragma unroll
    for (int i = 0; i < BM / NWARPS; ++i) {
        const int row = warp + i * NWARPS;
        const float4 v = *reinterpret_cast<const float4*>(&sm.Cs[row][lane * 4]);
        *reinterpret_cast<float4*>(&C[static_cast<std::size_t>(row) * N + bn + lane * 4]) = v;
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_opt;
    static bool init = false;
    if (!init) {  // ask for the full shared carveout so 2 blocks stay resident per SM
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        init = true;
    }
    const dim3 grid(N / BN);
    gemm_kernel<<<grid, THREADS, 0, stream>>>(A, B, C);
}
