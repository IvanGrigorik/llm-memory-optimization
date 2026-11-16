// Round 9: 448 blocks of 32x64 (2 warps, 32x32 tiles), 3 stages, 4 blocks/SM so every SM holds
// 3-4 blocks instead of 1-2. Rotating slot counters (STAGES=3 is not a power of two).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstddef>

namespace gemm_cfg {
constexpr int M = 32, N = 28672, K = 8192;
constexpr int BN = 64, BK = 32, STAGES = 3, THREADS = 64;
constexpr int APAD = BK + 8;                             // 40 halves = 80 B -> rows shift 20 banks
constexpr int BPAD = BN + 8;                             // 72 halves = 144 B -> rows shift 4 banks
constexpr int CSPAD = BN + 4;                            // padded fp32 staging stride
constexpr int NUM_K = K / BK;                            // 256
constexpr int NUM_N = N / BN;                            // 448 blocks, all resident (4/SM)
constexpr int MAIN_K = NUM_K - (STAGES - 1);             // 254 pipelined steps, 2 drain steps
constexpr int AS_BYTES = STAGES * M * APAD * (int)sizeof(__half);
constexpr int BS_BYTES = STAGES * BK * BPAD * (int)sizeof(__half);
constexpr int SMEM_BYTES = AS_BYTES + BS_BYTES;          // 21504 B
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

// C[M,N] = A[M,K] * B[K,N], row-major. Each block owns 32x64 columns of C; each of the 2 warps
// owns all 32 rows x 32 columns, so an A fragment feeds 2x2 accumulators.
__global__ void __launch_bounds__(gemm_cfg::THREADS, 4)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace nvcuda;
    using namespace gemm_cfg;

    __shared__ __align__(128) unsigned char smem[SMEM_BYTES];
    __half (*As)[M][APAD] = reinterpret_cast<__half (*)[M][APAD]>(smem);
    __half (*Bs)[BK][BPAD] = reinterpret_cast<__half (*)[BK][BPAD]>(smem + AS_BYTES);

    const int tid = threadIdx.x;
    const int bn = blockIdx.x * BN;

    // A tile 32x32 -> 128 chunks (two per thread); B tile 32x64 -> 256 chunks (four per thread).
    auto load_stage = [&](int slot, int tile) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * THREADS;
            const int r = idx >> 2, c = (idx & 3) << 3;
            cp_async_16(&As[slot][r][c], A + r * K + tile * BK + c);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * THREADS;
            const int r = idx >> 3, c = (idx & 7) << 3;
            cp_async_16(&Bs[slot][r][c], B + (std::size_t)(tile * BK + r) * N + bn + c);
        }
        cp_async_commit();
    };

    const int wn = tid >> 5;                                       // 1x2 warps, 32x32 per warp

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

    int ld_slot = STAGES - 1, cp_slot = 0;
    for (int kt = 0; kt < MAIN_K; ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        load_stage(ld_slot, kt + STAGES - 1);
        ld_slot = (ld_slot + 1 == STAGES) ? 0 : ld_slot + 1;
        compute_stage(cp_slot);
        cp_slot = (cp_slot + 1 == STAGES) ? 0 : cp_slot + 1;
    }
    cp_async_wait<1>();
    __syncthreads();
    compute_stage(cp_slot);
    cp_slot = (cp_slot + 1 == STAGES) ? 0 : cp_slot + 1;
    cp_async_wait<0>();
    __syncthreads();
    compute_stage(cp_slot);

    // Epilogue: stage the 32x64 fp32 tile in shared (padded stride), then write with 16 B stores.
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
        const int row = idx >> 4;                                  // 16 float4 per row of 64 floats
        const int col = (idx & 15) << 2;
        *reinterpret_cast<float4*>(C + (std::size_t)row * N + bn + col) =
            *reinterpret_cast<const float4*>(Cs + row * CSPAD + col);
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_cfg;
    gemm_kernel<<<dim3(NUM_N), THREADS, 0, stream>>>(A, B, C);
}
