// Optimized FP16xFP16->FP32 GEMM, fixed shape M=32, N=28672, K=8192. Only this file may change.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_pipeline.h>
#include <cstddef>

namespace gopt {
constexpr int M = 32, N = 28672, K = 8192;                 // the only shape this kernel must handle
constexpr int BM = 32, BN = 512, BK = 32;                  // block = all of M, 512 columns of N
constexpr int THREADS = 512;                               // 16 warps, each 32 rows x 32 cols of C
constexpr int STAGES = 2;                                  // double buffer, 36 KB per tile
constexpr int AS_LD = BK + 8;                              // padded strides, both 16B aligned
constexpr int BS_LD = BN + 8;
constexpr int NK = K / BK;                                 // 256 k-tiles
constexpr int AS_BYTES = BM * AS_LD * 2;                   // 2560
constexpr int BS_BYTES = BK * BS_LD * 2;                   // 33280
constexpr int SMEM_BYTES = STAGES * (AS_BYTES + BS_BYTES); // 71680
static_assert(N % BN == 0 && K % BK == 0 && M % BM == 0, "tiles must divide the shape");
}  // namespace gopt

// 16-byte cp.async that also asks L2 to pull a 256 B granule around the address, so the
// memory controller sees long, aligned bursts instead of isolated 32 B sectors.
__device__ __forceinline__ void cp_async_b16_l2(void* dst_smem, const void* src) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst_smem));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" :: "r"(s), "l"(src));
}

// C[M,N] = A[M,K] * B[K,N], all row-major. Each block owns 32 x 512 outputs over the full K,
// so a B row segment is 1 KB (1 KB aligned) and every warp cp.async moves 512 B contiguous
// inside one row. Each warp holds all 32 rows of A plus 32 columns of B, so B is read from
// shared exactly once. Two-stage pipeline: one 36 KB tile streams in while the other is used.
__global__ void __launch_bounds__(gopt::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gopt;
    extern __shared__ __align__(16) char smem[];
    __half (*As)[BM][AS_LD] = reinterpret_cast<__half (*)[BM][AS_LD]>(smem);
    __half (*Bs)[BK][BS_LD] = reinterpret_cast<__half (*)[BK][BS_LD]>(smem + STAGES * AS_BYTES);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;           // 0..15 -> columns 32*warp .. +31
    const int lane = tid & 31;
    const int bn   = blockIdx.x * BN;

    const int a_row = tid >> 2;          // 0..31 (used by tid < 128)
    const int a_off = (tid & 3) * 8;     // 0,8,16,24
    const int b_col = lane * 8;          // 0..248 within a 512 B row half

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    auto issue = [&](int kt) {
        const int s  = kt & (STAGES - 1);
        const int k0 = kt * BK;
        if (tid < 128) {
            __pipeline_memcpy_async(&As[s][a_row][a_off],
                                    A + (std::size_t)a_row * K + k0 + a_off, 16);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * THREADS;      // 0..2047: 32 rows x 64 chunks
            const int r   = idx >> 6;
            const int c   = (idx & 63) * 8;
            cp_async_b16_l2(&Bs[s][r][c], B + (std::size_t)(k0 + r) * N + bn + c);
        }
    };

    issue(0);
    __pipeline_commit();

    for (int kt = 0; kt < NK; ++kt) {
        __pipeline_wait_prior(STAGES - 2);   // tile kt has landed
        __syncthreads();                     // all warps see it; the other buffer is free
        const int s   = kt & (STAGES - 1);
        const int nxt = kt + STAGES - 1;
        if (nxt < NK) issue(nxt);            // start tile kt+1 before computing tile kt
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
