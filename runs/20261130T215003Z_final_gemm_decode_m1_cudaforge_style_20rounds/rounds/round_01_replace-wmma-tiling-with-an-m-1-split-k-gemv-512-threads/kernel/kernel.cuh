// Baseline FP16 x FP16 -> FP32 GEMM on tensor cores (WMMA) for one fixed shape. Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace gemm_baseline {
constexpr int M = 1, N = 28672, K = 8192;
constexpr int BN = 64;
constexpr int THREADS = 512;
constexpr int KG = 16;
constexpr int K_PER_KG = K / KG;
}  // namespace gemm_baseline

// C[M,N] = A[M,K] * B[K,N], all row-major.
__global__ void __launch_bounds__(512) gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                                   float* __restrict__ C) {
    using namespace gemm_baseline;
    __shared__ __align__(16) __half As[K];
    __shared__ __align__(16) float2 partial[KG][32];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int kg = tid >> 5;
    const int bn = blockIdx.x * BN;

    // Load A row to shared memory once per block.
    for (int i = tid; i < K; i += THREADS) {
        As[i] = A[i];
    }
    __syncthreads();

    float sum0 = 0.0f;
    float sum1 = 0.0f;

    const int k_start = kg * K_PER_KG;
    const int k_end = k_start + K_PER_KG;

    // Each thread accumulates its K/16 slice for two adjacent columns.
    #pragma unroll 4
    for (int k = k_start; k < k_end; ++k) {
        const float a = __half2float(As[k]);
        const std::size_t offset = static_cast<std::size_t>(k) * N + bn + 2 * lane;
        const __half2 b2 = *reinterpret_cast<const __half2*>(&B[offset]);
        const float2 bf = __half22float2(b2);
        sum0 += a * bf.x;
        sum1 += a * bf.y;
    }

    partial[kg][lane] = make_float2(sum0, sum1);
    __syncthreads();

    // Reduce the 16 partial sums and write C.
    if (tid < 32) {
        float2 total = partial[0][lane];
        #pragma unroll
        for (int g = 1; g < KG; ++g) {
            const float2 p = partial[g][lane];
            total.x += p.x;
            total.y += p.y;
        }
        const int col = bn + 2 * lane;
        C[col] = total.x;
        C[col + 1] = total.y;
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_baseline;
    const dim3 grid(N / BN);
    gemm_kernel<<<grid, THREADS, 0, stream>>>(A, B, C);
}
