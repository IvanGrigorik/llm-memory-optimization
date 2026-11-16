// FP16 x FP16 -> FP32 GEMM (M=32, N=28672, K=8192) on tensor cores (WMMA).
// Each block owns a 128-column slice of B and walks all of K with a 4-stage cp.async
// pipeline (wait_group<2>, so three tiles stay in flight). 8 warps, each owning 16 columns.
// 224 blocks, 2 per SM, all resident in one wave.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_baseline {
constexpr int M = 32, N = 28672, K = 8192;  // the only shape this kernel must handle
constexpr int BN = 128, BK = 32, THREADS = 256, STAGES = 4;
constexpr int APAD = BK + 8, BPAD = BN + 8;  // +8 halves = 16 B row padding (conflict-free wmma reads)
static_assert(N % BN == 0 && K % BK == 0 && M == 32, "shape must match the tiles");
}  // namespace gemm_baseline

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int n>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(n)); }

// C[M,N] = A[M,K] * B[K,N], all row-major. Block b computes C[:, 128b : 128b+128].
// Warp w owns columns [16w, 16w+16) for both 16-row halves of M.
__global__ void __launch_bounds__(256, 2) gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                                     float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_baseline;
    __shared__ __align__(128) __half As[STAGES][M][APAD];
    __shared__ __align__(128) __half Bs[STAGES][BK][BPAD];

    const int tid = threadIdx.x, warp = tid / 32;
    const int bn = blockIdx.x * BN;
    const int ar = tid / 4, ac = (tid % 4) * 8;  // A: 32 rows x 4 chunks of 8 halves (threads < 128)

    auto load_stage = [&](int s, int kt) {
        const int k0 = kt * BK;
        if (tid < 128) cp_async16(&As[s][ar][ac], A + static_cast<std::size_t>(ar) * K + k0 + ac);
#pragma unroll
        for (int i = 0; i < 2; ++i) {  // B: 32 rows x 16 chunks of 8 halves, 2 per thread
            const int idx = tid + i * THREADS, r = idx / 16, c = (idx % 16) * 8;
            cp_async16(&Bs[s][r][c], B + static_cast<std::size_t>(k0 + r) * N + bn + c);
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) wmma::fill_fragment(acc[i], 0.0f);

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
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b;
#pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], &As[s][i * 16][kk], APAD);
            wmma::load_matrix_sync(b, &Bs[s][kk][warp * 16], BPAD);
#pragma unroll
            for (int i = 0; i < 2; ++i) wmma::mma_sync(acc[i], a[i], b, acc[i]);
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i)
        wmma::store_matrix_sync(C + static_cast<std::size_t>(i * 16) * N + bn + warp * 16, acc[i], N,
                                wmma::mem_row_major);
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_baseline;
    const dim3 grid(N / BN);
    gemm_kernel<<<grid, THREADS, 0, stream>>>(A, B, C);
}
