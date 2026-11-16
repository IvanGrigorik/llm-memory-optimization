// Optimized FP16xFP16->FP32 GEMM, fixed shape M=32, N=28672, K=8192. Only this file may change.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_pipeline.h>
#include <cstddef>

namespace gopt {
constexpr int M = 32, N = 28672, K = 8192;                 // the only shape this kernel must handle
constexpr int BM = 32, BN = 512, BK = 16;                  // block = all of M, 512 columns of N
constexpr int THREADS = 512;                               // 16 warps, each 32 rows x 32 cols of C
constexpr int STAGES = 3;                                  // two 18 KB tiles in flight (32 k-rows)
constexpr int AS_LD = BK + 8;                              // padded strides, both 16B aligned
constexpr int BS_LD = BN + 8;
constexpr int NK = K / BK;                                 // 512 k-tiles
constexpr int AS_BYTES = BM * AS_LD * 2;                   // 1536
constexpr int BS_BYTES = BK * BS_LD * 2;                   // 16640
constexpr int SMEM_BYTES = STAGES * (AS_BYTES + BS_BYTES); // 54528
static_assert(N % BN == 0 && K % BK == 0 && M % BM == 0, "tiles must divide the shape");
}  // namespace gopt

// Plain 16-byte cp.async into shared memory (L1 bypass, no L2 prefetch granule).
__device__ __forceinline__ void cp_async_b16(void* dst_smem, const void* src) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(src));
}

// C[M,N] = A[M,K] * B[K,N], all row-major. Best measured configuration: each block owns
// 32 x 512 outputs over the full K, so a B row segment is 1 KB (1 KB aligned) and every warp
// cp.async moves 512 B contiguous inside one row; 56 blocks are all resident at once. A
// three-stage cp.async pipeline holds two tiles (32 k-rows, 36 KB) in flight per block, which
// measured as the DRAM page-locality optimum -- one tile starves the stream, four spread it
// over too many pages. Each warp keeps all 32 rows of A in two fragments, so B is read from
// shared memory exactly once. Padded shared strides give conflict-free ldmatrix, and the
// accumulators go straight to C with store_matrix_sync (100% sector efficiency).
__global__ void __launch_bounds__(gopt::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gopt;
    extern __shared__ __align__(16) char smem[];
    __half (*As)[BM][AS_LD] = reinterpret_cast<__half (*)[BM][AS_LD]>(smem);
    __half (*Bs)[BK][BS_LD] = reinterpret_cast<__half (*)[BK][BS_LD]>(smem + STAGES * AS_BYTES);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;           // 0..15 -> columns 32*warp .. +31
    const int bn   = blockIdx.x * BN;

    const int a_row = tid >> 1;          // 0..31 (used by tid < 64)
    const int a_off = (tid & 1) * 8;     // 0 or 8: two 16 B chunks per 32 B A row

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
        if (tid < 64) {
            __pipeline_memcpy_async(&As[s][a_row][a_off],
                                    A + (std::size_t)a_row * K + k0 + a_off, 16);
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * THREADS;      // 0..1023: 16 rows x 64 chunks
            const int r   = idx >> 6;
            const int c   = (idx & 63) * 8;
            cp_async_b16(&Bs[s][r][c], B + (std::size_t)(k0 + r) * N + bn + c);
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
        wmma::load_matrix_sync(af[0], &As[s][0][0], AS_LD);
        wmma::load_matrix_sync(af[1], &As[s][16][0], AS_LD);
        wmma::load_matrix_sync(bf[0], &Bs[s][0][warp * 32], BS_LD);
        wmma::load_matrix_sync(bf[1], &Bs[s][0][warp * 32 + 16], BS_LD);
        wmma::mma_sync(acc[0][0], af[0], bf[0], acc[0][0]);
        wmma::mma_sync(acc[0][1], af[0], bf[1], acc[0][1]);
        wmma::mma_sync(acc[1][0], af[1], bf[0], acc[1][0]);
        wmma::mma_sync(acc[1][1], af[1], bf[1], acc[1][1]);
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
