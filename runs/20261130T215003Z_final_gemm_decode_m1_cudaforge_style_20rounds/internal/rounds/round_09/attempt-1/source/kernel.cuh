#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace gemm_baseline {
constexpr int M = 1, N = 28672, K = 8192;
constexpr int BN = 256;
constexpr int THREADS = 256;
constexpr int K_SPLITS = 8;
constexpr int K_PER_SPLIT = K / K_SPLITS;        // 1024
constexpr int KG = 8;
constexpr int K_PER_KG = K_PER_SPLIT / KG;       // 128
constexpr int COLS_PER_THREAD = 8;
constexpr int WARPS = THREADS / 32;              // 8
}  // namespace gemm_baseline

__global__ void __launch_bounds__(256, 6) gemm_kernel(const __half* __restrict__ A,
                                                      const __half* __restrict__ B,
                                                      float* __restrict__ C) {
    using namespace gemm_baseline;

    __shared__ __align__(16) float partial[WARPS][COLS_PER_THREAD][32];

    const int tid = threadIdx.x;
    const int lane = tid & 31;          // 0..31
    const int warp = tid >> 5;          // 0..7
    const int col_base = lane * COLS_PER_THREAD;
    const int bn = blockIdx.x * BN;
    const int split = blockIdx.y;       // 0..7

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    const int k_start = split * K_PER_SPLIT + warp * K_PER_KG;
    const int b_col = bn + col_base;
    const __half2* A2 = reinterpret_cast<const __half2*>(A);
    int half2_idx = k_start >> 1;

    #define ACCUM_UINT4(raw, a) do { \
        __half2 h = *reinterpret_cast<const __half2*>(&(raw).x); \
        float2 f = __half22float2(h); \
        acc0 = fmaf((a), f.x, acc0); acc1 = fmaf((a), f.y, acc1); \
        h = *reinterpret_cast<const __half2*>(&(raw).y); \
        f = __half22float2(h); \
        acc2 = fmaf((a), f.x, acc2); acc3 = fmaf((a), f.y, acc3); \
        h = *reinterpret_cast<const __half2*>(&(raw).z); \
        f = __half22float2(h); \
        acc4 = fmaf((a), f.x, acc4); acc5 = fmaf((a), f.y, acc5); \
        h = *reinterpret_cast<const __half2*>(&(raw).w); \
        f = __half22float2(h); \
        acc6 = fmaf((a), f.x, acc6); acc7 = fmaf((a), f.y, acc7); \
    } while (0)

    #pragma unroll 1
    for (int step = 0; step < K_PER_KG; step += 8) {
        const __half* p = B + (k_start + step) * N + b_col;

        // Process B's 8 rows in two groups of 4 to reduce live registers.
        {
            uint4 r0 = __ldg(reinterpret_cast<const uint4*>(p));
            uint4 r1 = __ldg(reinterpret_cast<const uint4*>(p + N));
            uint4 r2 = __ldg(reinterpret_cast<const uint4*>(p + 2 * N));
            uint4 r3 = __ldg(reinterpret_cast<const uint4*>(p + 3 * N));

            __half2 a01 = __ldg(A2 + half2_idx);
            float2 af01 = __half22float2(a01);
            ACCUM_UINT4(r0, af01.x);
            ACCUM_UINT4(r1, af01.y);

            __half2 a23 = __ldg(A2 + half2_idx + 1);
            float2 af23 = __half22float2(a23);
            ACCUM_UINT4(r2, af23.x);
            ACCUM_UINT4(r3, af23.y);
        }

        {
            uint4 r4 = __ldg(reinterpret_cast<const uint4*>(p + 4 * N));
            uint4 r5 = __ldg(reinterpret_cast<const uint4*>(p + 5 * N));
            uint4 r6 = __ldg(reinterpret_cast<const uint4*>(p + 6 * N));
            uint4 r7 = __ldg(reinterpret_cast<const uint4*>(p + 7 * N));

            __half2 a45 = __ldg(A2 + half2_idx + 2);
            float2 af45 = __half22float2(a45);
            ACCUM_UINT4(r4, af45.x);
            ACCUM_UINT4(r5, af45.y);

            __half2 a67 = __ldg(A2 + half2_idx + 3);
            float2 af67 = __half22float2(a67);
            ACCUM_UINT4(r6, af67.x);
            ACCUM_UINT4(r7, af67.y);
        }

        half2_idx += 4;
    }
    #undef ACCUM_UINT4

    // Write per-warp partial sums to shared memory.
    partial[warp][0][lane] = acc0;
    partial[warp][1][lane] = acc1;
    partial[warp][2][lane] = acc2;
    partial[warp][3][lane] = acc3;
    partial[warp][4][lane] = acc4;
    partial[warp][5][lane] = acc5;
    partial[warp][6][lane] = acc6;
    partial[warp][7][lane] = acc7;
    __syncthreads();

    // Reduce across KG warps and write to C.
    // Bank-conflict-free mapping: each thread handles column lane*8 + warp.
    const int col = lane * COLS_PER_THREAD + warp;
    float sum = 0.0f;
    #pragma unroll
    for (int g = 0; g < KG; ++g) {
        sum += partial[g][warp][lane];
    }
    atomicAdd(&C[bn + col], sum);
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_baseline;
    cudaMemsetAsync(C, 0, N * sizeof(float), stream);
    const dim3 grid(N / BN, K_SPLITS);
    gemm_kernel<<<grid, THREADS, 0, stream>>>(A, B, C);
}
