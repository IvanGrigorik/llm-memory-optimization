// FP16 x FP16 -> FP32 GEMM on tensor cores (WMMA). Only this file is editable.
// Changes vs. baseline: 128x128x32 block tile, 8 warps (64x32 each), 4-stage cp.async
// pipeline with 16-byte vector loads, padded shared tiles (bank-conflict free), and
// grouped block raster for L2 reuse.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_baseline {
constexpr int M = 16384, N = 16384, K = 16384;  // the only shape this kernel must handle
constexpr int BM = 128, BN = 128, BK = 32, THREADS = 256, STAGES = 4;
constexpr int A_LD = BK + 8;   // 40 halves: 80-B row stride, conflict-light, 16-B aligned
constexpr int B_LD = BN + 8;   // 136 halves: 272-B row stride
constexpr int A_STAGE = BM * A_LD;
constexpr int B_STAGE = BK * B_LD;
constexpr size_t SMEM_BYTES = size_t(STAGES) * (A_STAGE + B_STAGE) * sizeof(__half);
constexpr int MT = M / BM, NT = N / BN, GROUP = 8;
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "shape must be tile multiple");
static_assert(MT % GROUP == 0, "grouping needs MT multiple of GROUP");
}  // namespace gemm_baseline

__device__ __forceinline__ void cp_async16(void* smem_ptr, const void* gptr) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gptr));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int NPEND>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(NPEND)); }

__global__ void __launch_bounds__(256, 1) gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                                     float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_baseline;
    extern __shared__ __align__(256) unsigned char smem_raw[];
    __half* smem = reinterpret_cast<__half*>(smem_raw);

    // Grouped raster: consecutive blocks share a band of A row-tiles.
    const int bid = blockIdx.x;
    const int per_group = GROUP * NT;
    const int first_m = (bid / per_group) * GROUP;
    const int rem = bid % per_group;
    const int bm = (first_m + rem % GROUP) * BM;
    const int bn = (rem / GROUP) * BN;

    const int tid = threadIdx.x, warp = tid / 32;
    const int wm = warp / 4, wn = warp % 4;  // 2 x 4 warps, each 64 x 32 outputs

    auto load_stage = [&](int stage, int k0) {
        __half* as = smem + stage * (A_STAGE + B_STAGE);
        __half* bs = as + A_STAGE;
        for (int c = tid; c < BM * BK / 8; c += THREADS) {  // 512 chunks of 8 halves
            const int r = c / (BK / 8), cc = c % (BK / 8);
            cp_async16(as + r * A_LD + cc * 8, A + static_cast<std::size_t>(bm + r) * K + k0 + cc * 8);
        }
        for (int c = tid; c < BK * BN / 8; c += THREADS) {
            const int r = c / (BN / 8), cc = c % (BN / 8);
            cp_async16(bs + r * B_LD + cc * 8, B + static_cast<std::size_t>(k0 + r) * N + bn + cc * 8);
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    constexpr int KT = K / BK;
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        load_stage(s, s * BK);
        cp_async_commit();
    }

    for (int kt = 0; kt < KT; ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        const int pf = kt + STAGES - 1;
        if (pf < KT) load_stage(pf % STAGES, pf * BK);
        cp_async_commit();

        const __half* as = smem + (kt % STAGES) * (A_STAGE + B_STAGE);
        const __half* bs = as + A_STAGE;
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[4];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[2];
            #pragma unroll
            for (int i = 0; i < 4; ++i) wmma::load_matrix_sync(a[i], as + (wm * 64 + i * 16) * A_LD + kk, A_LD);
            #pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], bs + kk * B_LD + wn * 32 + j * 16, B_LD);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        }
    }
    cp_async_wait<0>();

    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float* dst = C + static_cast<std::size_t>(bm + wm * 64 + i * 16) * N + bn + wn * 32 + j * 16;
            wmma::store_matrix_sync(dst, acc[i][j], N, wmma::mem_row_major);
        }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_baseline;
    cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(SMEM_BYTES));
    const dim3 grid(MT * NT);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
