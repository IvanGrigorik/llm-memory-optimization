// Optimized FP16xFP16->FP32 GEMM, fixed shape M=32, N=28672, K=8192. Only this file may change.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_pipeline.h>
#include <cstddef>

namespace gopt {
constexpr int M = 32, N = 28672, K = 8192;                 // the only shape this kernel must handle
constexpr int BM = 32, BN = 448, BK = 32;                  // block = all of M, 448 columns of N
constexpr int THREADS = 448;                               // 14 warps, each 32 rows x 32 cols of C
constexpr int STAGES = 3;                                  // 3-deep pipeline, 31 KB per tile
constexpr int AS_LD = BK + 8;                              // padded strides, both 16B aligned
constexpr int BS_LD = BN + 8;
constexpr int NK = K / BK;                                 // 256 k-tiles
constexpr int BROW_CH = BN / 8;                            // 56 sixteen-byte chunks per B row
constexpr int AS_BYTES = BM * AS_LD * 2;                   // 2560
constexpr int BS_BYTES = BK * BS_LD * 2;                   // 29184
constexpr int SMEM_BYTES = STAGES * (AS_BYTES + BS_BYTES); // 95232
static_assert(N % BN == 0 && K % BK == 0 && M % BM == 0, "tiles must divide the shape");
static_assert(SMEM_BYTES <= 101376, "must fit the opt-in shared memory cap");
}  // namespace gopt

// C[M,N] = A[M,K] * B[K,N], all row-major. Each block owns 32 x 448 outputs over the full K,
// so a B row segment is 896 B. 64 blocks (up from 56) cover more SMs while keeping the long
// contiguous runs, and a 3-deep cp.async pipeline holds 63 KB of B in flight per block so a
// block always has at least one tile outstanding while it consumes the current one. Each warp
// keeps all 32 rows of A, so B is read from shared memory exactly once.
__global__ void __launch_bounds__(gopt::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gopt;
    extern __shared__ __align__(16) char smem[];
    __half (*As)[BM][AS_LD] = reinterpret_cast<__half (*)[BM][AS_LD]>(smem);
    __half (*Bs)[BK][BS_LD] = reinterpret_cast<__half (*)[BK][BS_LD]>(smem + STAGES * AS_BYTES);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;           // 0..13 -> columns 32*warp .. +31
    const int bn   = blockIdx.x * BN;

    const int a_row = tid >> 2;          // 0..31 (used by tid < 128)
    const int a_off = (tid & 3) * 8;     // 0,8,16,24

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    auto issue = [&](int kt) {
        const int s  = kt % STAGES;
        const int k0 = kt * BK;
        if (tid < 128) {
            __pipeline_memcpy_async(&As[s][a_row][a_off],
                                    A + (std::size_t)a_row * K + k0 + a_off, 16);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * THREADS;      // 0..1791: 32 rows x 56 chunks
            const int r   = idx / BROW_CH;
            const int c   = (idx % BROW_CH) * 8;
            __pipeline_memcpy_async(&Bs[s][r][c],
                                    B + (std::size_t)(k0 + r) * N + bn + c, 16);
        }
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) { issue(s); __pipeline_commit(); }

    for (int kt = 0; kt < NK; ++kt) {
        __pipeline_wait_prior(STAGES - 2);   // tile kt has landed
        __syncthreads();                     // all warps see it; buffer kt-1 is now free
        const int s   = kt % STAGES;
        const int nxt = kt + STAGES - 1;
        if (nxt < NK) issue(nxt);            // refill the buffer just retired
        __pipeline_commit();
        #pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks) {
            wmma::load_matrix_sync(af[0], &As[s][0][ks * 16], AS_LD);
            wmma::load_matrix_sync(af[1], &As[s][16][ks * 16], AS_LD);
            wmma::load_matrix_sync(bf[0], &Bs[s][ks * 16][warp * 32], BS_LD);
            wmma::load_matrix_sync(bf[1], &Bs[s][ks * 16][warp * 32 + 16], BS_LD);
            wmma::mma_sync(acc[0][0], af[0], bf[0], acc[0][0]);
            wmma::mma_sync(acc[0][1], af[0], bf[1], acc[0][1]);
            wmma::mma_sync(acc[1][0], af[1], bf[0], acc[1][0]);
            wmma::mma_sync(acc[1][1], af[1], bf[1], acc[1][1]);
        }
    }
    __pipeline_wait_prior(0);

    float* cbase = C + (std::size_t)(warp * 32) + bn;
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(cbase + (std::size_t)(i * 16) * N + j * 16, acc[i][j], N,
                                    wmma::mem_row_major);
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gopt;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        configured = true;
    }
    gemm_kernel<<<dim3(N / BN), THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
