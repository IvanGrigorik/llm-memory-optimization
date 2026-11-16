// FP16 x FP16 -> FP32 GEMM (WMMA) specialized to M=N=32768, K=256.
// vs round 0: 128x128 tile / 256 threads, 2-stage cp.async pipeline with
// 16 B vector loads, padded shared tiles (no bank conflicts), float4 C stores.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_baseline {
constexpr int M = 32768, N = 32768, K = 256;               // the only shape this kernel must handle
constexpr int BM = 128, BN = 128, BK = 32;
constexpr int THREADS = 256;                               // 8 warps in a 4x2 layout
constexpr int WARP_M = 4, WARP_N = 2;
constexpr int WM = BM / WARP_M, WN = BN / WARP_N;          // 32 x 64 outputs per warp
constexpr int MF = WM / 16, NF = WN / 16;                  // 2 x 4 wmma fragments
constexpr int KSTEPS = K / BK;                             // 8 pipelined stages
constexpr int LDA = BK + 8, LDB = BN + 8;                  // row padding -> conflict-free ldmatrix
constexpr int EPI_STRIDE = 20;                             // padded per-warp staging rows
constexpr int EPI_WARPS = WARP_M * WARP_N;
constexpr int EPI_FLOATS = EPI_WARPS * 16 * EPI_STRIDE;
static_assert(M % BM == 0 && N % BN == 0, "shape must be a multiple of the tile");
}  // namespace gemm_baseline

// 16 B global -> shared copy that does not block the issuing warp.
__device__ __forceinline__ void cp_async_16(void* dst, const void* src) {
    unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(d), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" : : : "memory"); }
template <int NG>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" : : "n"(NG) : "memory"); }

namespace gemm_baseline {
// The pipeline stages are dead by the time C is written, so the epilogue reuses them.
union SharedStorage {
    struct {
        __half A[2][BM][LDA];
        __half B[2][BK][LDB];
    } pipe;
    float epi[EPI_FLOATS];
};

// Coalesced 16 B copies of the A (BM x BK) and B (BK x BN) tiles into one stage.
__device__ __forceinline__ void load_stage(const __half* __restrict__ A, const __half* __restrict__ B,
                                           __half (*As)[LDA], __half (*Bs)[LDB], int bm, int bn, int k0,
                                           int tid) {
    #pragma unroll
    for (int e = tid; e < BM * (BK / 8); e += THREADS) {
        const int r = e / (BK / 8), c = (e % (BK / 8)) * 8;
        cp_async_16(&As[r][c], A + static_cast<size_t>(bm + r) * K + k0 + c);
    }
    #pragma unroll
    for (int e = tid; e < BK * (BN / 8); e += THREADS) {
        const int r = e / (BN / 8), c = (e % (BN / 8)) * 8;
        cp_async_16(&Bs[r][c], B + static_cast<size_t>(k0 + r) * N + bn + c);
    }
}
}  // namespace gemm_baseline

// Each block computes a 128x128 tile of C with 8 warps (4x2), warp tile 32x64.
// Two cp.async stages overlap the global->shared traffic with the mma work; the
// shared rows are padded so ldmatrix hits 32 different banks; C is written from
// each warp's padded staging tile with float4 stores.
__global__ void __launch_bounds__(gemm_baseline::THREADS, 2)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_baseline;
    __shared__ __align__(16) SharedStorage smem;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp / WARP_N, wn = warp % WARP_N;
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[MF];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf[NF];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[MF][NF];
    #pragma unroll
    for (int i = 0; i < MF; ++i)
        #pragma unroll
        for (int j = 0; j < NF; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    load_stage(A, B, smem.pipe.A[0], smem.pipe.B[0], bm, bn, 0, tid);
    cp_commit();

    #pragma unroll
    for (int kb = 0; kb < KSTEPS; ++kb) {
        const int s = kb & 1;
        if (kb + 1 < KSTEPS) {
            load_stage(A, B, smem.pipe.A[s ^ 1], smem.pipe.B[s ^ 1], bm, bn, (kb + 1) * BK, tid);
            cp_commit();
            cp_wait<1>();   // current stage has landed, the next one stays in flight
        } else {
            cp_wait<0>();
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            #pragma unroll
            for (int i = 0; i < MF; ++i)
                wmma::load_matrix_sync(af[i], &smem.pipe.A[s][wm * WM + i * 16][kk], LDA);
            #pragma unroll
            for (int j = 0; j < NF; ++j)
                wmma::load_matrix_sync(bf[j], &smem.pipe.B[s][kk][wn * WN + j * 16], LDB);
            #pragma unroll
            for (int i = 0; i < MF; ++i)
                #pragma unroll
                for (int j = 0; j < NF; ++j) wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
        }
        __syncthreads();
    }

    float* base = smem.epi + warp * (16 * EPI_STRIDE);
    #pragma unroll
    for (int i = 0; i < MF; ++i)
        #pragma unroll
        for (int j = 0; j < NF; ++j) {
            wmma::store_matrix_sync(base, acc[i][j], EPI_STRIDE, wmma::mem_row_major);
            __syncwarp();
            const int r0 = bm + wm * WM + i * 16, c0 = bn + wn * WN + j * 16;
            #pragma unroll
            for (int p = lane; p < 64; p += 32) {
                const int rr = p >> 2, cc = (p & 3) * 4;
                const float4 v = *reinterpret_cast<const float4*>(base + rr * EPI_STRIDE + cc);
                *reinterpret_cast<float4*>(C + static_cast<size_t>(r0 + rr) * N + c0 + cc) = v;
            }
            __syncwarp();
        }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    const dim3 grid(gemm_baseline::N / gemm_baseline::BN, gemm_baseline::M / gemm_baseline::BM);
    gemm_kernel<<<grid, gemm_baseline::THREADS, 0, stream>>>(A, B, C);
}
