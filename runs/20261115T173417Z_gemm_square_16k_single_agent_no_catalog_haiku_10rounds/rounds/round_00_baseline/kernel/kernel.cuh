// Baseline FP16 x FP16 -> FP32 GEMM on tensor cores (WMMA) for one fixed shape. Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_baseline {
constexpr int M = 16384, N = 16384, K = 16384;                 // the only shape this kernel must handle
constexpr int BM = 64, BN = 64, BK = 16, THREADS = 128;  // 4 warps in a 2x2 layout, 32x32 outputs each
constexpr bool ROW_TAIL = M % BM != 0;                   // only rows can be ragged for these shapes
static_assert(N % BN == 0 && K % BK == 0, "N and K must be multiples of the tile");
}  // namespace gemm_baseline

// C[M,N] = A[M,K] * B[K,N], all row-major. Each block computes a 64x64 tile of C.
// Per 16-wide K step, the block copies the A and B tiles from global into shared
// memory with scalar half loads, waits at __syncthreads, runs the WMMA 16x16x16
// multiplies, and waits again. There is one shared-memory stage, no padding, and no
// copy/compute overlap. Each warp stages its accumulators through shared memory and
// stores them with scalar writes (rows past M are skipped when M is not a multiple of 64).
__global__ void __launch_bounds__(128) gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                                   float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_baseline;
    __shared__ __align__(32) __half As[BM][BK];
    __shared__ __align__(32) __half Bs[BK][BN];
    __shared__ __align__(32) float Cs[THREADS / 32][16][16];

    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int wm = warp / 2, wn = warp % 2;
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    const __half zero = __float2half(0.0f);
    for (int k0 = 0; k0 < K; k0 += BK) {
        for (int e = tid; e < BM * BK; e += THREADS) {
            const int r = e / BK, c = e % BK, gr = bm + r;
            As[r][c] = (!ROW_TAIL || gr < M) ? A[static_cast<std::size_t>(gr) * K + k0 + c] : zero;
        }
        for (int e = tid; e < BK * BN; e += THREADS) {
            const int r = e / BN, c = e % BN;
            Bs[r][c] = B[static_cast<std::size_t>(k0 + r) * N + bn + c];
        }
        __syncthreads();
        for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], &As[wm * 32 + i * 16][0], BK);
        for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(b[j], &Bs[0][wn * 32 + j * 16], BN);
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
        __syncthreads();
    }

    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(&Cs[warp][0][0], acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                const int r = bm + wm * 32 + i * 16 + e / 16, c = bn + wn * 32 + j * 16 + e % 16;
                if (!ROW_TAIL || r < M) C[static_cast<std::size_t>(r) * N + c] = Cs[warp][e / 16][e % 16];
            }
            __syncwarp();
        }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_baseline;
    const dim3 grid(N / BN, (M + BM - 1) / BM);
    gemm_kernel<<<grid, THREADS, 0, stream>>>(A, B, C);
}
