// FP16 x FP16 -> FP32 GEMM (M=32, N=28672, K=8192) on tensor cores (WMMA), stream-K.
// 142 persistent blocks (one per SM) each take an equal contiguous slice of the
// 28672 (column-tile x k-tile) iterations. A column tile split across blocks is
// reduced with global float atomics into a zeroed C (cudaMemsetAsync on the stream).
// 5-stage cp.async pipeline (wait_group<3>), 8 warps with 32 columns each.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_baseline {
constexpr int M = 32, N = 28672, K = 8192;  // the only shape this kernel must handle
constexpr int BN = 256, BK = 32, GEMM_NTHR = 256, STAGES = 5;
constexpr int APAD = BK + 8, BPAD = BN + 8;  // +8 halves = 16 B row padding (conflict-free wmma reads)
constexpr int A_STAGE = M * APAD, B_STAGE = BK * BPAD;  // elements per stage
constexpr int KT = K / BK;                    // k-tiles per column tile (256)
constexpr int NT = N / BN;                    // column tiles (112)
constexpr int TOTAL_IT = NT * KT;             // stream-K iterations (28672)
constexpr int GEMM_GRID = 142;                // persistent blocks, one per SM
constexpr size_t PIPE_BYTES = size_t(STAGES) * (A_STAGE + B_STAGE) * sizeof(__half);  // 97280
constexpr size_t SCR_BYTES = 4096;            // 4 x 1 KB fragment scratch for flushes
constexpr size_t GEMM_SMEM_BYTES = PIPE_BYTES + SCR_BYTES;  // 101376
static_assert(N % BN == 0 && K % BK == 0 && M == 32, "shape must match the tiles");
static_assert(GEMM_SMEM_BYTES <= 101376, "smem exceeds opt-in limit");
}  // namespace gemm_baseline

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int n>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(n)); }

// Stream-K: block b runs iterations [it0, it1) of the flattened (tile, k-tile) space.
// Each time the column tile changes, the fragments are flushed with atomicAdd into C.
__global__ void __launch_bounds__(gemm_baseline::GEMM_NTHR, 1) gemm_kernel(const __half* __restrict__ A,
                                                                        const __half* __restrict__ B,
                                                                        float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_baseline;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);  // [STAGES][M][APAD]
    __half* Bs = As + STAGES * A_STAGE;                // [STAGES][BK][BPAD]
    float* scr = reinterpret_cast<float*>(smem_raw + PIPE_BYTES);  // [4][16][16]

    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int it0 = (blockIdx.x * TOTAL_IT) / GEMM_GRID, it1 = ((blockIdx.x + 1) * TOTAL_IT) / GEMM_GRID;
    const int n = it1 - it0;
    const int ar = tid / 4, ac = (tid % 4) * 8;  // A: 32 rows x 4 chunks of 8 halves (threads < 128)

    auto load_stage = [&](int s, int j) {
        const int it = it0 + j, tt = it / KT, kt = it % KT;
        const int k0 = kt * BK, bn = tt * BN;
        if (tid < 128) cp_async16(As + s * A_STAGE + ar * APAD + ac, A + static_cast<std::size_t>(ar) * K + k0 + ac);
#pragma unroll
        for (int i = 0; i < 4; ++i) {  // B: 32 rows x 32 chunks of 8 halves, 4 per thread
            const int idx = tid + i * GEMM_NTHR, r = idx / 32, c = (idx % 32) * 8;
            cp_async16(Bs + s * B_STAGE + r * BPAD + c, B + static_cast<std::size_t>(k0 + r) * N + bn + c);
        }
    };

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
    auto zero_acc = [&]() {
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);
    };

    // Reduce this block's partial sums of column tile tt into C (atomics; C is pre-zeroed).
    // Warps 0-3 flush in phase 0, warps 4-7 in phase 1, so 4 KB of scratch suffices.
    auto flush = [&](int tt) {
        const int bn = tt * BN;
        for (int phase = 0; phase < 2; ++phase) {
            if ((warp >> 2) == phase) {
                float* my = scr + (warp & 3) * 256;
#pragma unroll
                for (int i = 0; i < 2; ++i)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        wmma::store_matrix_sync(my, acc[i][j], 16, wmma::mem_row_major);
                        __syncwarp();
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int idx = lane + 32 * e, r = idx >> 4, c = idx & 15;
                            atomicAdd(C + static_cast<std::size_t>(i * 16 + r) * N + bn + warp * 32 + j * 16 + c, my[idx]);
                        }
                        __syncwarp();
                    }
            }
            __syncthreads();
        }
    };

    zero_acc();
    int cur_tile = it0 / KT;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < n) load_stage(s, s);
        cp_async_commit();
    }

    for (int j = 0; j < n; ++j) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        const int nj = j + STAGES - 1;
        if (nj < n) load_stage(nj % STAGES, nj);
        cp_async_commit();

        const int tile = (it0 + j) / KT;
        if (tile != cur_tile) {
            flush(cur_tile);
            zero_acc();
            cur_tile = tile;
        }

        const int s = j % STAGES;
        const __half* As_s = As + s * A_STAGE;
        const __half* Bs_s = Bs + s * B_STAGE;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(a[i], As_s + i * 16 * APAD + kk, APAD);
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) wmma::load_matrix_sync(b[jj], Bs_s + kk * BPAD + warp * 32 + jj * 16, BPAD);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int jj = 0; jj < 2; ++jj) wmma::mma_sync(acc[i][jj], a[i], b[jj], acc[i][jj]);
        }
    }
    flush(cur_tile);
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(gemm_baseline::GEMM_SMEM_BYTES));
    cudaMemsetAsync(C, 0, sizeof(float) * gemm_baseline::M * gemm_baseline::N, stream);  // atomics need zeroed C
    gemm_kernel<<<gemm_baseline::GEMM_GRID, gemm_baseline::GEMM_NTHR, gemm_baseline::GEMM_SMEM_BYTES, stream>>>(A, B, C);
}
