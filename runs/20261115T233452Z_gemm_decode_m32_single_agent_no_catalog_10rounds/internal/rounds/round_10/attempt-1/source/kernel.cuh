// Final: round 6 (best: 536.8 us, 96.8% DRAM) plus a padded fp32 staging stride in the epilogue.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_cfg {
constexpr int M = 32, N = 28672, K = 8192;
constexpr int BN = 128, BK = 32, STAGES = 4, THREADS = 128;
constexpr int APAD = BK + 8;                             // 40 halves = 80 B -> ldmatrix rows shift 20 banks
constexpr int BPAD = BN + 8;                             // 136 halves = 272 B -> rows shift 4 banks
constexpr int CSPAD = BN + 4;                            // 132 floats = 528 B -> staging rows shift 4 banks
constexpr int NUM_K = K / BK;                            // 256
constexpr int NUM_N = N / BN;                            // 224 blocks, all resident (2/SM)
constexpr int MAIN_K = NUM_K - (STAGES - 1);             // 253 pipelined steps, 3 drain steps
constexpr int AS_BYTES = STAGES * M * APAD * (int)sizeof(__half);
constexpr int BS_BYTES = STAGES * BK * BPAD * (int)sizeof(__half);
constexpr int SMEM_BYTES = AS_BYTES + BS_BYTES;          // 45056 B
static_assert(N % BN == 0 && K % BK == 0, "tiles must divide the shape");
}  // namespace gemm_cfg

__device__ __forceinline__ void cp_async_16(void* dst, const void* src) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int NN>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(NN) : "memory");
}

// C[M,N] = A[M,K] * B[K,N], row-major. Each block owns 32x128 columns of C and streams the
// full K of B through a 4-deep cp.async pipeline; each of the 4 warps owns all 32 rows x
// 32 columns, so an A fragment feeds 2x2 accumulators.
__global__ void __launch_bounds__(gemm_cfg::THREADS, 2)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_cfg;

    __shared__ __align__(128) unsigned char smem[SMEM_BYTES];
    __half (*As)[M][APAD] = reinterpret_cast<__half (*)[M][APAD]>(smem);
    __half (*Bs)[BK][BPAD] = reinterpret_cast<__half (*)[BK][BPAD]>(smem + AS_BYTES);

    const int tid = threadIdx.x;
    const int bn = blockIdx.x * BN;

    // 16-byte chunk coordinates: A tile 32x32 -> 128 chunks (one per thread),
    // B tile 32x128 -> 512 chunks (four per thread).
    const int a_row = tid >> 2, a_col = (tid & 3) << 3;

    auto load_stage = [&](int slot, int tile) {
        cp_async_16(&As[slot][a_row][a_col], A + a_row * K + tile * BK + a_col);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * THREADS;
            const int r = idx >> 4, c = (idx & 15) << 3;
            cp_async_16(&Bs[slot][r][c], B + (std::size_t)(tile * BK + r) * N + bn + c);
        }
        cp_async_commit();
    };

    const int wn = tid >> 5;                                       // 1x4 warps, 32x32 per warp

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> af[2];
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> bf[2];
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j) wmma::fill_fragment(acc[i][j], 0.0f);

    auto compute_stage = [&](int s) {
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
#pragma unroll
            for (int i = 0; i < 2; ++i) wmma::load_matrix_sync(af[i], &As[s][i * 16][kk], APAD);
#pragma unroll
            for (int j = 0; j < 2; ++j) wmma::load_matrix_sync(bf[j], &Bs[s][kk][wn * 32 + j * 16], BPAD);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) wmma::mma_sync(acc[i][j], af[i], bf[j], acc[i][j]);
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
    cp_async_wait<2>();
    __syncthreads();
    compute_stage(MAIN_K & (STAGES - 1));
    cp_async_wait<1>();
    __syncthreads();
    compute_stage((MAIN_K + 1) & (STAGES - 1));
    cp_async_wait<0>();
    __syncthreads();
    compute_stage((MAIN_K + 2) & (STAGES - 1));

    // Epilogue: stage the 32x128 fp32 tile in shared with a padded stride, then write 16 B stores.
    __syncthreads();
    float* Cs = reinterpret_cast<float*>(smem);
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
            wmma::store_matrix_sync(&Cs[(i * 16) * CSPAD + wn * 32 + j * 16], acc[i][j], CSPAD,
                                    wmma::mem_row_major);
    __syncthreads();

#pragma unroll
    for (int i = 0; i < (M * BN / 4) / THREADS; ++i) {
        const int idx = tid + i * THREADS;
        const int row = idx >> 5;                                  // 32 float4 per row of 128 floats
        const int col = (idx & 31) << 2;
        *reinterpret_cast<float4*>(C + (std::size_t)row * N + bn + col) =
            *reinterpret_cast<const float4*>(Cs + row * CSPAD + col);
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_cfg;
    gemm_kernel<<<dim3(NUM_N), THREADS, 0, stream>>>(A, B, C);
}
