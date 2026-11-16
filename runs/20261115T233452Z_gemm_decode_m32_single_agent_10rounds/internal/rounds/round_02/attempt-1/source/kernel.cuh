// Optimized FP16xFP16->FP32 GEMM, fixed shape M=32, N=28672, K=8192. Only this file may change.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_pipeline.h>
#include <cstddef>

namespace gopt {
constexpr int M = 32, N = 28672, K = 8192;                 // the only shape this kernel must handle
constexpr int BM = 32, BN = 128, BK = 64;                  // block = all of M, 128 columns of N
constexpr int THREADS = 256;                               // 8 warps in a 2x4 layout (16 rows x 32 cols each)
constexpr int STAGES = 2;                                  // double buffer: one 22 KB tile always in flight
constexpr int AS_LD = BK + 8;                              // padded strides, both 16B aligned
constexpr int BS_LD = BN + 8;
constexpr int NK = K / BK;                                 // 128 k-tiles
static_assert(N % BN == 0 && K % BK == 0 && M % BM == 0, "tiles must divide the shape");
}  // namespace gopt

// C[M,N] = A[M,K] * B[K,N], all row-major. Each block owns 32 x 128 outputs over the full K.
// Doubling BN halves the number of blocks (224, all resident at 2 per SM) and doubles the
// contiguous run of B read per row (256 B), while halving the redundant L2 traffic for A.
// BK=64 halves the barrier count versus round 1. Each thread issues five 16-byte cp.async
// copies (1 x A + 4 x B) into a two-deep circular buffer; wait_prior(0) right before the
// refill lets tile k+1 stream in while the tensor cores eat tile k.
__global__ void __launch_bounds__(gopt::THREADS, 2)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gopt;
    __shared__ __align__(16) __half As[STAGES][BM][AS_LD];
    __shared__ __align__(16) __half Bs[STAGES][BK][BS_LD];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int wm   = warp >> 2;          // 16-row half of C
    const int wn   = warp & 3;           // 32-column quarter of C
    const int bn   = blockIdx.x * BN;

    // vector copy indices: 256 threads -> 256 A chunks (32 rows x 8) and 4 x 256 B chunks (64 x 16)
    const int a_row = tid >> 3;          // 0..31
    const int a_off = (tid & 7) * 8;     // 0..56
    const int b_row = tid >> 4;          // 0..15
    const int b_off = (tid & 15) * 8;    // 0..120

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);

    auto issue = [&](int kt) {
        const int s  = kt & (STAGES - 1);
        const int k0 = kt * BK;
        __pipeline_memcpy_async(&As[s][a_row][a_off],
                                A + (std::size_t)a_row * K + k0 + a_off, 16);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = b_row + i * 16;
            __pipeline_memcpy_async(&Bs[s][r][b_off],
                                    B + (std::size_t)(k0 + r) * N + bn + b_off, 16);
        }
    };

    issue(0);
    __pipeline_commit();

    for (int kt = 0; kt < NK; ++kt) {
        __pipeline_wait_prior(STAGES - 2);   // tile kt has landed
        __syncthreads();                     // all warps see it; the other buffer is now free
        const int s   = kt & (STAGES - 1);
        const int nxt = kt + STAGES - 1;
        if (nxt < NK) issue(nxt);            // start tile kt+1 before computing tile kt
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
