// Round 3: round-1 shape (4 blocks/SM) + L2::256B prefetch on B + exact pipeline drain.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_cfg {
constexpr int M = 32, N = 28672, K = 8192;
constexpr int BN = 64, BK = 32, STAGES = 4, THREADS = 128;
constexpr int NUM_K = K / BK;                            // 256
constexpr int NUM_N = N / BN;                            // 448 blocks, all resident (4/SM)
constexpr int MAIN_K = NUM_K - (STAGES - 1);             // 253 pipelined steps, 3 drain steps
constexpr int AS_BYTES = STAGES * M * BK * (int)sizeof(__half);
constexpr int SMEM_BYTES = AS_BYTES + STAGES * BK * BN * (int)sizeof(__half);  // 24 KB
static_assert(N % BN == 0 && K % BK == 0, "tiles must divide the shape");
}  // namespace gemm_cfg

__device__ __forceinline__ void cp_async_16(void* dst, const void* src) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src));
}
// Same copy with a 256 B L2 prefetch: the adjacent 128 B belongs to the next block's tile.
__device__ __forceinline__ void cp_async_16_pf256(void* dst, const void* src) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16;\n" ::"r"(s), "l"(src));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int NN>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(NN) : "memory");
}

// C[M,N] = A[M,K] * B[K,N], row-major. Each block owns 32x64 columns of C and streams the
// full K of B for those columns through a 4-deep cp.async pipeline (16 B per copy).
__global__ void __launch_bounds__(gemm_cfg::THREADS, 4)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_cfg;

    __shared__ __align__(128) unsigned char smem[SMEM_BYTES];
    __half (*As)[M][BK] = reinterpret_cast<__half (*)[M][BK]>(smem);
    __half (*Bs)[BK][BN] = reinterpret_cast<__half (*)[BK][BN]>(smem + AS_BYTES);

    const int tid = threadIdx.x;
    const int bn = blockIdx.x * BN;

    // 16-byte chunk coordinates, fixed per thread for the whole kernel.
    const int a_row = tid >> 2, a_col = (tid & 3) << 3;             // A tile: 32 rows x 32 cols
    const int b_row0 = tid >> 3, b_col0 = (tid & 7) << 3;          // B tile: 32 rows x 64 cols
    const int b_row1 = b_row0 + 16;

    auto load_stage = [&](int slot, int tile) {
        cp_async_16(&As[slot][a_row][a_col], A + a_row * K + tile * BK + a_col);
        cp_async_16_pf256(&Bs[slot][b_row0][b_col0], B + (std::size_t)(tile * BK + b_row0) * N + bn + b_col0);
        cp_async_16_pf256(&Bs[slot][b_row1][b_col0], B + (std::size_t)(tile * BK + b_row1) * N + bn + b_col0);
        cp_async_commit();
    };

    const int warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1;                       // 2x2 warps, 16x32 per warp

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);

    auto compute_stage = [&](int s) {
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            wmma::load_matrix_sync(af, &As[s][wm * 16][kk], BK);
            wmma::load_matrix_sync(bf[0], &Bs[s][kk][wn * 32], BN);
            wmma::load_matrix_sync(bf[1], &Bs[s][kk][wn * 32 + 16], BN);
            wmma::mma_sync(acc[0], af, bf[0], acc[0]);
            wmma::mma_sync(acc[1], af, bf[1], acc[1]);
        }
    };

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) load_stage(s, s);

    for (int kt = 0; kt < MAIN_K; ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        load_stage((kt + STAGES - 1) & (STAGES - 1), kt + STAGES - 1);
        compute_stage(kt & (STAGES - 1));
    }
    // Drain: 3 committed groups left, no more copies issued.
    cp_async_wait<2>();
    __syncthreads();
    compute_stage(MAIN_K & (STAGES - 1));
    cp_async_wait<1>();
    __syncthreads();
    compute_stage((MAIN_K + 1) & (STAGES - 1));
    cp_async_wait<0>();
    __syncthreads();
    compute_stage((MAIN_K + 2) & (STAGES - 1));

    // Epilogue: stage the 32x64 fp32 tile in shared, then write it out with 16 B stores.
    __syncthreads();
    float* Cs = reinterpret_cast<float*>(smem);
    wmma::store_matrix_sync(&Cs[(wm * 16) * BN + wn * 32], acc[0], BN, wmma::mem_row_major);
    wmma::store_matrix_sync(&Cs[(wm * 16) * BN + wn * 32 + 16], acc[1], BN, wmma::mem_row_major);
    __syncthreads();

    const float4* Cs4 = reinterpret_cast<const float4*>(Cs);
#pragma unroll
    for (int i = 0; i < (M * BN / 4) / THREADS; ++i) {
        const int idx = tid + i * THREADS;
        const int row = idx >> 4;                                  // 16 float4 per row of 64 floats
        const int col = (idx & 15) << 2;
        *reinterpret_cast<float4*>(C + (std::size_t)row * N + bn + col) = Cs4[idx];
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_cfg;
    gemm_kernel<<<dim3(NUM_N), THREADS, 0, stream>>>(A, B, C);
}
