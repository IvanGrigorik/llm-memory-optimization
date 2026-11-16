// Optimized FP16xFP16->FP32 GEMM, fixed shape M=32, N=28672, K=8192. Only this file may change.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_pipeline.h>
#include <cstddef>

namespace gopt {
constexpr int M = 32, N = 28672, K = 8192;                 // the only shape this kernel must handle
constexpr int BM = 32, BN = 256, BK = 32;                  // block = all of M, 256 columns of N
constexpr int THREADS = 512;                               // 16 warps in a 2x8 layout (16 rows x 32 cols each)
constexpr int STAGES = 3;                                  // 3-deep cp.async pipeline (dynamic smem)
constexpr int AS_LD = BK + 8;                              // padded strides, both 16B aligned
constexpr int BS_LD = BN + 8;
constexpr int NK = K / BK;                                 // 256 k-tiles
constexpr int AS_BYTES = BM * AS_LD * 2;                   // 2560
constexpr int BS_BYTES = BK * BS_LD * 2;                   // 16896
constexpr int SMEM_BYTES = STAGES * (AS_BYTES + BS_BYTES); // 58368
static_assert(N % BN == 0 && K % BK == 0 && M % BM == 0, "tiles must divide the shape");
}  // namespace gopt

// C[M,N] = A[M,K] * B[K,N], all row-major. Each block owns 32 x 256 outputs over the full K.
// BN=256 doubles the contiguous run of B fetched per row to 512 B (one full warp copy per row),
// which cuts DRAM page activations, and drops the redundant L2 traffic for A to 56 MB. A warp
// covers 512 B of a B row per cp.async, so global_load requests are 16 sectors of pure payload.
// Dynamic shared memory (58 KB) allows 3 stages, so two 19 KB tiles stay in flight per block.
__global__ void __launch_bounds__(gopt::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gopt;
    extern __shared__ __align__(16) char smem[];
    __half (*As)[BM][AS_LD] = reinterpret_cast<__half (*)[BM][AS_LD]>(smem);
    __half (*Bs)[BK][BS_LD] = reinterpret_cast<__half (*)[BK][BS_LD]>(smem + STAGES * AS_BYTES);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int wm   = warp >> 3;          // 16-row half of C
    const int wn   = warp & 7;           // 32-column slice of C
    const int bn   = blockIdx.x * BN;

    // vector copy indices: 512 threads -> 2 x 256 B chunks (32 rows x 32) and 128 A chunks
    const int a_row = tid >> 2;          // 0..31 (used by tid < 128)
    const int a_off = (tid & 3) * 8;     // 0,8,16,24
    const int b_row = tid >> 5;          // 0..15
    const int b_off = (tid & 31) * 8;    // 0..248, one full row segment per warp

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);

    auto issue = [&](int kt) {
        const int s  = kt % STAGES;
        const int k0 = kt * BK;
        if (tid < 128) {
            __pipeline_memcpy_async(&As[s][a_row][a_off],
                                    A + (std::size_t)a_row * K + k0 + a_off, 16);
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int r = b_row + i * 16;
            __pipeline_memcpy_async(&Bs[s][r][b_off],
                                    B + (std::size_t)(k0 + r) * N + bn + b_off, 16);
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
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        configured = true;
    }
    gemm_kernel<<<dim3(N / BN), THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
