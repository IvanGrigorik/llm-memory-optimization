#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cuda_pipeline.h>
#include <cstddef>

namespace gemm_opt {
constexpr int M = 1, N = 28672, K = 8192;
constexpr int BN = 256;
constexpr int THREADS = 256;
constexpr int K_SPLITS = 8;
constexpr int K_PER_SPLIT = K / K_SPLITS;        // 1024
constexpr int WARPS = THREADS / 32;              // 8
constexpr int COLS_PER_THREAD = 8;
constexpr int ITERATIONS = K_PER_SPLIT / WARPS;  // 128
}  // namespace gemm_opt

__global__ void __launch_bounds__(256, 4) gemm_kernel(const __half* __restrict__ A,
                                                      const __half* __restrict__ B,
                                                      float* __restrict__ C) {
    using namespace gemm_opt;

    union SharedStorage {
        __half B[2][WARPS][BN];                  // 2 * 8 * 256 halfs = 8192 bytes
        float red[WARPS][COLS_PER_THREAD][32];   // 8 * 8 * 32 floats = 8192 bytes
    };
    __shared__ __align__(16) SharedStorage smem;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;                   // 0..7
    const int bn = blockIdx.x * BN;
    const int split = blockIdx.y;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    const int col = lane * COLS_PER_THREAD;      // 0..248
    const __half* B_ptr = B + (split * K_PER_SPLIT + warp) * N + bn + col;
    const __half* A_ptr = A + (split * K_PER_SPLIT + warp);

    // Preload iteration 0 into buffer 0.
    __pipeline_memcpy_async(&smem.B[0][warp][col], B_ptr, 16);
    __pipeline_commit();

    #pragma unroll 1
    for (int it = 0; it < ITERATIONS; ++it) {
        const int buf = it & 1;
        const int next_buf = (it + 1) & 1;

        if (it + 1 < ITERATIONS) {
            const __half* next_B = B_ptr + WARPS * N;
            __pipeline_memcpy_async(&smem.B[next_buf][warp][col], next_B, 16);
            __pipeline_commit();
            __pipeline_wait_prior(1);
        } else {
            __pipeline_wait_prior(0);
        }

        uint4 braw = *reinterpret_cast<const uint4*>(&smem.B[buf][warp][col]);
        float a = __half2float(__ldg(A_ptr));

        __half2 h0 = *reinterpret_cast<const __half2*>(&braw.x);
        float2 f0 = __half22float2(h0);
        acc0 = fmaf(a, f0.x, acc0);
        acc1 = fmaf(a, f0.y, acc1);

        __half2 h1 = *reinterpret_cast<const __half2*>(&braw.y);
        float2 f1 = __half22float2(h1);
        acc2 = fmaf(a, f1.x, acc2);
        acc3 = fmaf(a, f1.y, acc3);

        __half2 h2 = *reinterpret_cast<const __half2*>(&braw.z);
        float2 f2 = __half22float2(h2);
        acc4 = fmaf(a, f2.x, acc4);
        acc5 = fmaf(a, f2.y, acc5);

        __half2 h3 = *reinterpret_cast<const __half2*>(&braw.w);
        float2 f3 = __half22float2(h3);
        acc6 = fmaf(a, f3.x, acc6);
        acc7 = fmaf(a, f3.y, acc7);

        B_ptr += WARPS * N;
        A_ptr += WARPS;
    }

    __syncthreads();

    smem.red[warp][0][lane] = acc0;
    smem.red[warp][1][lane] = acc1;
    smem.red[warp][2][lane] = acc2;
    smem.red[warp][3][lane] = acc3;
    smem.red[warp][4][lane] = acc4;
    smem.red[warp][5][lane] = acc5;
    smem.red[warp][6][lane] = acc6;
    smem.red[warp][7][lane] = acc7;

    __syncthreads();

    const int out_col = lane * COLS_PER_THREAD + warp;
    float sum = 0.0f;
    #pragma unroll
    for (int g = 0; g < WARPS; ++g) {
        sum += smem.red[g][warp][lane];
    }
    atomicAdd(&C[bn + out_col], sum);
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_opt;
    cudaMemsetAsync(C, 0, N * sizeof(float), stream);
    const dim3 grid(N / BN, K_SPLITS);
    gemm_kernel<<<grid, THREADS, 0, stream>>>(A, B, C);
}
