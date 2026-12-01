#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace gemm_opt {
constexpr int M = 1, N = 28672, K = 8192;
constexpr int BN = 4096;
constexpr int THREADS = 256;
constexpr int K_SPLITS = 64;
constexpr int K_PER_SPLIT = K / K_SPLITS;        // 128
constexpr int WARPS = THREADS / 32;              // 8
constexpr int COLS_PER_WARP = BN / WARPS;        // 512
constexpr int COLS_PER_THREAD = COLS_PER_WARP / 32; // 16
}  // namespace gemm_opt

__global__ void __launch_bounds__(gemm_opt::THREADS, 6)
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

    const int warp_col = block_n + warp * COLS_PER_WARP;
    const int col0 = warp_col + lane * 8;       // first 8 columns
    const int col1 = col0 + 256;                // second 8 columns (offset by 32*8)

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    float acc8 = 0.0f, acc9 = 0.0f, acc10 = 0.0f, acc11 = 0.0f;
    float acc12 = 0.0f, acc13 = 0.0f, acc14 = 0.0f, acc15 = 0.0f;

    const __half* A_ptr = A + k_start;
    const __half* B_ptr0 = B + (size_t)k_start * N + col0;
    const __half* B_ptr1 = B_ptr0 + 256;

    #pragma unroll 4
    for (int i = 0; i < K_PER_SPLIT; ++i) {
        const float a = __half2float(*A_ptr);

        const uint4 b0 = *reinterpret_cast<const uint4*>(B_ptr0);
        const uint4 b1 = *reinterpret_cast<const uint4*>(B_ptr1);

        const __half2 h00 = *reinterpret_cast<const __half2*>(&b0.x);
        const float2 f00 = __half22float2(h00);
        acc0 = fmaf(a, f00.x, acc0);
        acc1 = fmaf(a, f00.y, acc1);

        const __half2 h01 = *reinterpret_cast<const __half2*>(&b0.y);
        const float2 f01 = __half22float2(h01);
        acc2 = fmaf(a, f01.x, acc2);
        acc3 = fmaf(a, f01.y, acc3);

        const __half2 h02 = *reinterpret_cast<const __half2*>(&b0.z);
        const float2 f02 = __half22float2(h02);
        acc4 = fmaf(a, f02.x, acc4);
        acc5 = fmaf(a, f02.y, acc5);

        const __half2 h03 = *reinterpret_cast<const __half2*>(&b0.w);
        const float2 f03 = __half22float2(h03);
        acc6 = fmaf(a, f03.x, acc6);
        acc7 = fmaf(a, f03.y, acc7);

        const __half2 h10 = *reinterpret_cast<const __half2*>(&b1.x);
        const float2 f10 = __half22float2(h10);
        acc8 = fmaf(a, f10.x, acc8);
        acc9 = fmaf(a, f10.y, acc9);

        const __half2 h11 = *reinterpret_cast<const __half2*>(&b1.y);
        const float2 f11 = __half22float2(h11);
        acc10 = fmaf(a, f11.x, acc10);
        acc11 = fmaf(a, f11.y, acc11);

        const __half2 h12 = *reinterpret_cast<const __half2*>(&b1.z);
        const float2 f12 = __half22float2(h12);
        acc12 = fmaf(a, f12.x, acc12);
        acc13 = fmaf(a, f12.y, acc13);

        const __half2 h13 = *reinterpret_cast<const __half2*>(&b1.w);
        const float2 f13 = __half22float2(h13);
        acc14 = fmaf(a, f13.x, acc14);
        acc15 = fmaf(a, f13.y, acc15);

        A_ptr++;
        B_ptr0 += N;
        B_ptr1 += N;
    }

    atomicAdd(&C[col0 + 0], acc0);
    atomicAdd(&C[col0 + 1], acc1);
    atomicAdd(&C[col0 + 2], acc2);
    atomicAdd(&C[col0 + 3], acc3);
    atomicAdd(&C[col0 + 4], acc4);
    atomicAdd(&C[col0 + 5], acc5);
    atomicAdd(&C[col0 + 6], acc6);
    atomicAdd(&C[col0 + 7], acc7);

    atomicAdd(&C[col1 + 0], acc8);
    atomicAdd(&C[col1 + 1], acc9);
    atomicAdd(&C[col1 + 2], acc10);
    atomicAdd(&C[col1 + 3], acc11);
    atomicAdd(&C[col1 + 4], acc12);
    atomicAdd(&C[col1 + 5], acc13);
    atomicAdd(&C[col1 + 6], acc14);
    atomicAdd(&C[col1 + 7], acc15);
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_opt;
    cudaMemsetAsync(C, 0, N * sizeof(float), stream);
    const dim3 grid(N / BN, K_SPLITS);
    gemm_kernel<<<grid, THREADS, 0, stream>>>(A, B, C);
}
