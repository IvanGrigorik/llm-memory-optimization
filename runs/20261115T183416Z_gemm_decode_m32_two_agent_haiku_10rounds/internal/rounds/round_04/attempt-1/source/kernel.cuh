// FP16 x FP16 -> FP32 GEMM (M=32, N=28672, K=8192) on tensor cores (WMMA).
// Each block owns a 256-column slice of B. Producer-consumer change: BK=16 with a 10-stage
// cp.async pipeline in dynamic smem (~97.5 KB), wait_group<8>, so nine tiles stay in flight.
// Bank conflicts: APAD=24 (48 B row stride) and BPAD=264 (528 B) keep wmma reads conflict-free.
// 8 warps, 32 columns each. 112 blocks, one per SM, all resident in one wave.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_baseline {
constexpr int M = 32, N = 28672, K = 8192;  // the only shape this kernel must handle
constexpr int BN = 256, BK = 16, THREADS = 256, STAGES = 10;
constexpr int APAD = BK + 8, BPAD = BN + 8;  // +8 halves = 16 B row padding (conflict-free wmma reads)
constexpr int A_STAGE = M * APAD, B_STAGE = BK * BPAD;  // elements per stage
constexpr size_t SMEM_BYTES = size_t(STAGES) * (A_STAGE + B_STAGE) * sizeof(__half);
static_assert(N % BN == 0 && K % BK == 0 && M == 32, "shape must match the tiles");
static_assert(SMEM_BYTES <= 101376 - 1024, "smem exceeds opt-in limit");
}  // namespace gemm_baseline

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int n>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(n)); }

// C[M,N] = A[M,K] * B[K,N], all row-major. Block b computes C[:, 256b : 256b+256].
// Warp w owns columns [32w, 32w+32) as two 16-wide fragments, for both 16-row halves of M.
__global__ void __launch_bounds__(256, 1) gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                                     float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_baseline;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);  // [STAGES][M][APAD]
    __half* Bs = As + STAGES * A_STAGE;                // [STAGES][BK][BPAD]

    const int tid = threadIdx.x, warp = tid / 32;
    const int bn = blockIdx.x * BN;
    const int ar = tid / 2, ac = (tid % 2) * 8;  // A: 32 rows x 2 chunks of 8 halves (threads < 64)

    auto load_stage = [&](int s, int kt) {
        const int k0 = kt * BK;
        if (tid < 64) cp_async16(As + s * A_STAGE + ar * APAD + ac, A + static_cast<std::size_t>(ar) * K + k0 + ac);
#pragma unroll
        for (int i = 0; i < 2; ++i) {  // B: 16 rows x 32 chunks of 8 halves, 2 per thread
            const int idx = tid + i * THREADS, r = idx / 32, c = (idx % 32) * 8;
            cp_async16(Bs + s * B_STAGE + r * BPAD + c, B + static_cast<std::size_t>(k0 + r) * N + bn + c);
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    constexpr int KT = K / BK;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        load_stage(s, s);
        cp_async_commit();
    }

    for (int kt = 0; kt < KT; ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        const int nk = kt + STAGES - 1;
        if (nk < KT) load_stage(nk % STAGES, nk);
        cp_async_commit();

        const int s = kt % STAGES;
        const __half* As_s = As + s * A_STAGE;
        const __half* Bs_s = Bs + s * B_STAGE;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], As_s + i * 16 * APAD + kk, APAD);
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], Bs_s + kk * BPAD + warp * 32 + j * 16, BPAD);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(C + static_cast<std::size_t>(i * 16) * N + bn + warp * 32 + j * 16, acc[i][j], N,
                                    wmma::mem_row_major);
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_baseline;
    const dim3 grid(N / BN);
    cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(SMEM_BYTES));
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
