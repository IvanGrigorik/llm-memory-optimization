#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace gemm_opt {
constexpr int M = 1, N = 28672, K = 8192;
constexpr int BN = 4096;
constexpr int THREADS = 512;
constexpr int K_SPLITS = 64;
constexpr int K_PER_SPLIT = K / K_SPLITS;        // 128
constexpr int WARPS = THREADS / 32;              // 16
constexpr int COLS_PER_WARP = BN / WARPS;        // 256
constexpr int COLS_PER_THREAD = COLS_PER_WARP / 32; // 8
}  // namespace gemm_opt

__global__ void __launch_bounds__(gemm_opt::THREADS, 3)
gemm_kernel(const __half* __restrict__ A,
            const __half* __restrict__ B,
            float* __restrict__ C) {
    using namespace gemm_opt;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int block_n = blockIdx.x * BN;
    const int split = blockIdx.y;
    const int k_start = split * K_PER_SPLIT;

    const int col = block_n + warp * COLS_PER_WARP + lane * COLS_PER_THREAD;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    const __half* B_ptr = B + (size_t)k_start * N + col;
    const __half* A_ptr = A + k_start;

    #pragma unroll 4
    for (int i = 0; i < K_PER_SPLIT; ++i) {
        const float a = __half2float(A_ptr[i]);
        const uint4 braw = *reinterpret_cast<const uint4*>(B_ptr + (size_t)i * N);

        const __half2 h0 = *reinterpret_cast<const __half2*>(&braw.x);
        const float2 f0 = __half22float2(h0);
        acc0 = fmaf(a, f0.x, acc0);
        acc1 = fmaf(a, f0.y, acc1);

        const __half2 h1 = *reinterpret_cast<const __half2*>(&braw.y);
        const float2 f1 = __half22float2(h1);
        acc2 = fmaf(a, f1.x, acc2);
        acc3 = fmaf(a, f1.y, acc3);

        const __half2 h2 = *reinterpret_cast<const __half2*>(&braw.z);
        const float2 f2 = __half22float2(h2);
        acc4 = fmaf(a, f2.x, acc4);
        acc5 = fmaf(a, f2.y, acc5);

        const __half2 h3 = *reinterpret_cast<const __half2*>(&braw.w);
        const float2 f3 = __half22float2(h3);
        acc6 = fmaf(a, f3.x, acc6);
        acc7 = fmaf(a, f3.y, acc7);
    }

    atomicAdd(&C[col], acc0);
    atomicAdd(&C[col + 1], acc1);
    atomicAdd(&C[col + 2], acc2);
    atomicAdd(&C[col + 3], acc3);
    atomicAdd(&C[col + 4], acc4);
    atomicAdd(&C[col + 5], acc5);
    atomicAdd(&C[col + 6], acc6);
    atomicAdd(&C[col + 7], acc7);
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_opt;
    cudaMemsetAsync(C, 0, N * sizeof(float), stream);
    const dim3 grid(N / BN, K_SPLITS);
    gemm_kernel<<<grid, THREADS, 0, stream>>>(A, B, C);
}
