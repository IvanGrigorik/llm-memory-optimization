// Optimized FP16xFP16->FP32 GEMM, fixed shape M=32, N=28672, K=8192. Only this file may change.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_pipeline.h>
#include <cstddef>

namespace gopt {
constexpr int M = 32, N = 28672, K = 8192;                 // the only shape this kernel must handle
constexpr int BM = 32, BN = 64, BK = 32;                   // one block = whole M, 64 columns of N
constexpr int THREADS = 128;                               // 4 warps in a 2x2 layout (16 rows x 32 cols each)
constexpr int STAGES = 3;                                  // cp.async pipeline depth
constexpr int AS_LD = BK + 8;                              // padded row stride (halves), 16B aligned
constexpr int BS_LD = BN + 8;
constexpr int NK = K / BK;                                 // 256 k-tiles
static_assert(N % BN == 0 && K % BK == 0 && M % BM == 0, "tiles must divide the shape");
}  // namespace gopt

// C[M,N] = A[M,K] * B[K,N], all row-major. Each block owns 32 x 64 outputs and the full K.
// Per k-tile every thread issues three 16-byte cp.async copies (1 x A, 2 x B) into a
// 3-deep circular shared buffer; wait_prior(1) + __syncthreads keeps 2 tiles in flight so
// the DRAM stream for tile k+2 is already running while tile k is fed to the tensor cores.
// Padded shared strides (BK+8, BN+8 halves) remove ldmatrix bank conflicts. The 448-block
// grid fits entirely on the device (4 blocks/SM), so there is no wave quantization, and the
// accumulators go straight to C with store_matrix_sync (no shared-memory round trip).
__global__ void __launch_bounds__(gopt::THREADS, 4)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gopt;
    __shared__ __align__(16) __half As[STAGES][BM][AS_LD];
    __shared__ __align__(16) __half Bs[STAGES][BK][BS_LD];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int wm   = warp >> 1;          // 16-row half of C
    const int wn   = warp & 1;           // 32-column half of C
    const int bn   = blockIdx.x * BN;

    // vector copy indices: 128 threads -> 128 A chunks (32x4) and 2x128 B chunks (32x8)
    const int a_row = tid >> 2;          // 0..31
    const int a_off = (tid & 3) * 8;     // 0,8,16,24
    const int b_row = tid >> 3;          // 0..15
    const int b_off = (tid & 7) * 8;     // 0..56

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);

    auto issue = [&](int kt) {
        const int s = kt % STAGES;
        const int k0 = kt * BK;
        __pipeline_memcpy_async(&As[s][a_row][a_off],
                                A + (std::size_t)a_row * K + k0 + a_off, 16);
        __pipeline_memcpy_async(&Bs[s][b_row][b_off],
                                B + (std::size_t)(k0 + b_row) * N + bn + b_off, 16);
        __pipeline_memcpy_async(&Bs[s][b_row + 16][b_off],
                                B + (std::size_t)(k0 + b_row + 16) * N + bn + b_off, 16);
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) { issue(s); __pipeline_commit(); }

    for (int kt = 0; kt < NK; ++kt) {
        __pipeline_wait_prior(STAGES - 2);   // tile kt has landed
        __syncthreads();                     // every warp sees it; also frees buffer kt-1
        const int s   = kt % STAGES;
        const int nxt = kt + STAGES - 1;
        if (nxt < NK) issue(nxt);            // refill the buffer just retired
        __pipeline_commit();
        #pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks) {
            wmma::load_matrix_sync(af, &As[s][wm * 16][ks * 16], AS_LD);
            wmma::load_matrix_sync(bf[0], &Bs[s][ks * 16][wn * 32], BS_LD);
            wmma::load_matrix_sync(bf[1], &Bs[s][ks * 16][wn * 32 + 16], BS_LD);
            wmma::mma_sync(acc[0], af, bf[0], acc[0]);
            wmma::mma_sync(acc[1], af, bf[1], acc[1]);
        }
    }
    __pipeline_wait_prior(0);

    float* cbase = C + (std::size_t)(wm * 16) * N + bn + wn * 32;
    wmma::store_matrix_sync(cbase, acc[0], N, wmma::mem_row_major);
    wmma::store_matrix_sync(cbase + 16, acc[1], N, wmma::mem_row_major);
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gopt;
    gemm_kernel<<<dim3(N / BN), THREADS, 0, stream>>>(A, B, C);
}
