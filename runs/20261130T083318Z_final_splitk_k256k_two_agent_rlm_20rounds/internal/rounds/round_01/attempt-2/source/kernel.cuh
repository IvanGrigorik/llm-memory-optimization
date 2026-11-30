// FP16 x FP16 -> FP32 GEMM (WMMA) for one fixed shape: 128x64x64 tile, 3-stage cp.async pipeline.
// Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_baseline {
constexpr int M = 1024, N = 1024, K = 262144;             // the only shape this kernel must handle
constexpr int BM = 128, BN = 64, BK = 64;                 // 8 x 16 = 128 blocks, no M/N tail
constexpr int THREADS = 256;                              // 8 warps, warp grid 4x2, warp tile 32x32
constexpr int STAGES = 3;
constexpr int LDA = BK + 8, LDB = BN + 8;                 // 72 halves = 144 B rows: no bank conflicts
constexpr int A_TILE = BM * LDA, B_TILE = BK * LDB;
constexpr int SMEM_BYTES = STAGES * (A_TILE + B_TILE) * static_cast<int>(sizeof(__half));  // 82944 B
constexpr int KTILES = K / BK;                            // 4096, exact
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "shape must be a multiple of the tile");
static_assert(SMEM_BYTES <= 101376, "shared memory per block limit");

__device__ __forceinline__ __half* stage_A(__half* smem, int s) { return smem + s * (A_TILE + B_TILE); }
__device__ __forceinline__ __half* stage_B(__half* smem, int s) { return stage_A(smem, s) + A_TILE; }

__device__ __forceinline__ void cp16(void* dst, const void* src) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0],[%1],16;\n" ::"r"(s), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N2>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N2)); }

// 16-byte coalesced async copies: A is 4 x 256 chunks, B is 2 x 256 chunks per thread.
__device__ __forceinline__ void load_stage(__half* smem, const __half* __restrict__ A, const __half* __restrict__ B,
                                           int bm, int bn, int tid, int s, int kt) {
    const int k0 = kt * BK;
    __half* a = stage_A(smem, s);
    __half* b = stage_B(smem, s);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int c = tid + i * THREADS, r = c >> 3, q = (c & 7) << 3;
        cp16(a + r * LDA + q, A + static_cast<std::size_t>(bm + r) * K + k0 + q);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = tid + i * THREADS, r = c >> 3, q = (c & 7) << 3;
        cp16(b + r * LDB + q, B + static_cast<std::size_t>(k0 + r) * N + bn + q);
    }
}

template <typename AccT, typename AFrag, typename BFrag>
__device__ __forceinline__ void compute_stage(const __half* sa, const __half* sb, int wm, int wn, AFrag (&a)[2],
                                             BFrag (&b)[2], AccT (&acc)[2][2]) {
    using namespace nvcuda;  // wmma is not visible outside the kernel otherwise
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
#pragma unroll
        for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], sa + (wm * 32 + i * 16) * LDA + kk, LDA);
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], sb + kk * LDB + (wn * 32 + j * 16), LDB);
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
    }
}
}  // namespace gemm_baseline

// C[M,N] = A[M,K] * B[K,N], all row-major.
__global__ void __launch_bounds__(256) gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                                   float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_baseline;
    extern __shared__ __align__(128) __half smem[];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1;
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    // prologue: STAGES-1 groups in flight
    for (int s = 0; s < STAGES - 1; ++s) {
        load_stage(smem, A, B, bm, bn, tid, s, s);
        cp_commit();
    }

    int cur = 0, nxt = STAGES - 1;
    for (int kt = 0; kt < KTILES; ++kt) {
        cp_wait<STAGES - 2>();  // tile kt is complete
        __syncthreads();        // and the buffer we refill below is free
        compute_stage(stage_A(smem, cur), stage_B(smem, cur), wm, wn, a, b, acc);
        const int nt = kt + STAGES - 1;
        if (nt < KTILES) load_stage(smem, A, B, bm, bn, tid, nxt, nt);  // uniform branch
        cp_commit();                                                    // always (empty at the tail)
        cur = (cur + 1 == STAGES) ? 0 : cur + 1;
        nxt = (nxt + 1 == STAGES) ? 0 : nxt + 1;
    }

    // epilogue: straight to global, 32-byte aligned offsets, each C element written once
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(&C[static_cast<std::size_t>(bm + wm * 32 + i * 16) * N + (bn + wn * 32 + j * 16)],
                                    acc[i][j], N, wmma::mem_row_major);
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_baseline;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        configured = true;
    }
    const dim3 grid(N / BN, M / BM);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
