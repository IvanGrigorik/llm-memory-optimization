
// FP16 x FP16 -> FP32 GEMM for the fixed decode shape M=32, N=28672, K=8192. Only file editable.
// Round 1 changes:
//  * Exposed load latency: synchronous scalar global->shared copies replaced by a 4-stage
//    cp.async pipeline (commit_group per k-tile, wait_group(STAGES-2)).
//  * Unvectorized loads: every global->shared transfer is one 16 B cp.async.cg; epilogue uses float4.
//  * Bank conflicts: shared tiles padded by 8 halves (A_LD=BK+8=40, B_LD=BN+8=136) so ldmatrix
//    wavefronts hit 32 distinct banks.
// BM=32 (all M rows in one block), BN=128, BK=32, 8 warps in a 2x4 layout, 2 blocks/SM.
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
constexpr int NWARPS = 8;                   // 2 (m) x 4 (n), each warp owns 16x32 of C
constexpr int THREADS = NWARPS * 32;
constexpr int PAD = 8;                      // half elements of row padding -> conflict-free ldmatrix
constexpr int A_LD = BK + PAD;
constexpr int B_LD = BN + PAD;
constexpr int B_CHUNKS = BK * BN / 8;       // 16 B chunks per B stage
constexpr int A_CHUNKS = BM * BK / 8;       // 16 B chunks per A stage
constexpr int B_PER_THREAD = B_CHUNKS / THREADS;
constexpr int K_ITERS = K / BK;
static_assert(N % BN == 0 && K % BK == 0 && BM == M, "shape must match the tile");
static_assert(B_CHUNKS % THREADS == 0 && A_CHUNKS <= THREADS, "chunk split");

struct Pipeline {
    __half As[STAGES][BM][A_LD];
    __half Bs[STAGES][BK][B_LD];
};
union SharedStorage {
    Pipeline pipe;
    float Cs[NWARPS][16][32];  // epilogue staging, aliases the pipeline buffers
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
__device__ __forceinline__ void load_stage(SharedStorage& sm, int stage, int k0, const __half* __restrict__ A,
                                          const __half* __restrict__ B, int bn, int tid) {
    constexpr int BC = BN / 8;  // 16 B chunks per B row
#pragma unroll
    for (int i = 0; i < B_PER_THREAD; ++i) {
        const int c = tid + i * THREADS;
        const int r = c / BC;
        const int cc = c - r * BC;
        cp_async16(&sm.pipe.Bs[stage][r][cc * 8],
                   B + static_cast<std::size_t>(k0 + r) * N + bn + cc * 8);
    }
    if (tid < A_CHUNKS) {
        constexpr int AC = BK / 8;  // 16 B chunks per A row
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
    const int wm = warp >> 2;  // 0..1 -> rows wm*16
    const int wn = warp & 3;   // 0..3 -> cols wn*32
    const int bn = blockIdx.x * BN;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fb0, fb1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {  // prologue: fill all but one stage
        load_stage(sm, s, s * BK, A, B, bn, tid);
        cp_commit();
    }

    int stage = 0;
    for (int kb = 0; kb < K_ITERS; ++kb) {
        cp_wait<STAGES - 2>();  // the oldest in-flight stage is now complete
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks) {
            wmma::load_matrix_sync(fa, &sm.pipe.As[stage][wm * 16][ks * 16], A_LD);
            wmma::load_matrix_sync(fb0, &sm.pipe.Bs[stage][ks * 16][wn * 32], B_LD);
            wmma::load_matrix_sync(fb1, &sm.pipe.Bs[stage][ks * 16][wn * 32 + 16], B_LD);
            wmma::mma_sync(acc0, fa, fb0, acc0);
            wmma::mma_sync(acc1, fa, fb1, acc1);
        }
        // Refill the stage that the previous iteration consumed (already fenced by the barrier).
        int pf = stage + (STAGES - 1);
        if (pf >= STAGES) pf -= STAGES;
        const int nk = kb + (STAGES - 1);
        if (nk < K_ITERS) load_stage(sm, pf, nk * BK, A, B, bn, tid);
        cp_commit();
        if (++stage == STAGES) stage = 0;
    }

    __syncthreads();  // all warps done reading the pipeline buffers before they are reused as Cs
    wmma::store_matrix_sync(&sm.Cs[warp][0][0], acc0, 32, wmma::mem_row_major);
    wmma::store_matrix_sync(&sm.Cs[warp][0][16], acc1, 32, wmma::mem_row_major);
    __syncwarp();
    const int r0 = lane >> 3;
    const int c4 = (lane & 7) * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = r0 + 4 * i;
        const float4 v = *reinterpret_cast<const float4*>(&sm.Cs[warp][row][c4]);
        const int gr = wm * 16 + row;
        const int gc = bn + wn * 32 + c4;
        *reinterpret_cast<float4*>(&C[static_cast<std::size_t>(gr) * N + gc]) = v;
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_opt;
    static bool init = false;
    if (!init) {  // ask for the full 100 KB shared carveout so 2 blocks stay resident per SM
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        init = true;
    }
    const dim3 grid(N / BN);
    gemm_kernel<<<grid, THREADS, 0, stream>>>(A, B, C);
}
