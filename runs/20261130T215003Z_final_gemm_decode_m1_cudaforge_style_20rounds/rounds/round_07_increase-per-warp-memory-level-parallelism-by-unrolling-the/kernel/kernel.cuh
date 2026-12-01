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
constexpr int KG = 4;
constexpr int K_PER_KG = K_PER_SPLIT / KG;       // 256
constexpr int COLS_PER_THREAD = 4;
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
    const int col_half = warp & 1;      // 0..1
    const int kg = warp >> 1;           // 0..3
    const int col_base = col_half * 128 + lane * COLS_PER_THREAD;
    const int bn = blockIdx.x * BN;
    const int split = blockIdx.y;       // 0..7

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const int k_start = split * K_PER_SPLIT + kg * K_PER_KG;
    const int b_col = bn + col_base;
    const __half2* A2 = reinterpret_cast<const __half2*>(A);
    int half2_idx = k_start >> 1;

    #define ACCUM_UINT2(raw, a) do { \
        __half2 h = *reinterpret_cast<const __half2*>(&(raw).x); \
        float2 f = __half22float2(h); \
        acc0 = fmaf((a), f.x, acc0); acc1 = fmaf((a), f.y, acc1); \
        h = *reinterpret_cast<const __half2*>(&(raw).y); \
        f = __half22float2(h); \
        acc2 = fmaf((a), f.x, acc2); acc3 = fmaf((a), f.y, acc3); \
    } while (0)

    #pragma unroll 1
    for (int step = 0; step < K_PER_KG; step += 16) {
        const __half* p = B + (k_start + step) * N + b_col;

        // Load 16 rows of B (uint2 = 4 halfs each)
        uint2 r0  = *reinterpret_cast<const uint2*>(p);
        uint2 r1  = *reinterpret_cast<const uint2*>(p + N);
        uint2 r2  = *reinterpret_cast<const uint2*>(p + 2 * N);
        uint2 r3  = *reinterpret_cast<const uint2*>(p + 3 * N);
        uint2 r4  = *reinterpret_cast<const uint2*>(p + 4 * N);
        uint2 r5  = *reinterpret_cast<const uint2*>(p + 5 * N);
        uint2 r6  = *reinterpret_cast<const uint2*>(p + 6 * N);
        uint2 r7  = *reinterpret_cast<const uint2*>(p + 7 * N);
        uint2 r8  = *reinterpret_cast<const uint2*>(p + 8 * N);
        uint2 r9  = *reinterpret_cast<const uint2*>(p + 9 * N);
        uint2 r10 = *reinterpret_cast<const uint2*>(p + 10 * N);
        uint2 r11 = *reinterpret_cast<const uint2*>(p + 11 * N);
        uint2 r12 = *reinterpret_cast<const uint2*>(p + 12 * N);
        uint2 r13 = *reinterpret_cast<const uint2*>(p + 13 * N);
        uint2 r14 = *reinterpret_cast<const uint2*>(p + 14 * N);
        uint2 r15 = *reinterpret_cast<const uint2*>(p + 15 * N);

        // Load A values and accumulate
        {
            __half2 a = __ldg(A2 + half2_idx);
            float2 af = __half22float2(a);
            ACCUM_UINT2(r0, af.x);
            ACCUM_UINT2(r1, af.y);
        }
        {
            __half2 a = __ldg(A2 + half2_idx + 1);
            float2 af = __half22float2(a);
            ACCUM_UINT2(r2, af.x);
            ACCUM_UINT2(r3, af.y);
        }
        {
            __half2 a = __ldg(A2 + half2_idx + 2);
            float2 af = __half22float2(a);
            ACCUM_UINT2(r4, af.x);
            ACCUM_UINT2(r5, af.y);
        }
        {
            __half2 a = __ldg(A2 + half2_idx + 3);
            float2 af = __half22float2(a);
            ACCUM_UINT2(r6, af.x);
            ACCUM_UINT2(r7, af.y);
        }
        {
            __half2 a = __ldg(A2 + half2_idx + 4);
            float2 af = __half22float2(a);
            ACCUM_UINT2(r8, af.x);
            ACCUM_UINT2(r9, af.y);
        }
        {
            __half2 a = __ldg(A2 + half2_idx + 5);
            float2 af = __half22float2(a);
            ACCUM_UINT2(r10, af.x);
            ACCUM_UINT2(r11, af.y);
        }
        {
            __half2 a = __ldg(A2 + half2_idx + 6);
            float2 af = __half22float2(a);
            ACCUM_UINT2(r12, af.x);
            ACCUM_UINT2(r13, af.y);
        }
        {
            __half2 a = __ldg(A2 + half2_idx + 7);
            float2 af = __half22float2(a);
            ACCUM_UINT2(r14, af.x);
            ACCUM_UINT2(r15, af.y);
        }
        half2_idx += 8;
    }
    #undef ACCUM_UINT2

    // Write per-warp partial sums to shared memory.
    partial[warp][0][lane] = acc0;
    partial[warp][1][lane] = acc1;
    partial[warp][2][lane] = acc2;
    partial[warp][3][lane] = acc3;
    __syncthreads();

    // Reduce across kg warps and write to C.
    const int col = tid;  // 0..255
    const int out_col_half = col >> 7; // 0..1
    const int l = col & 127;           // 0..127
    const int out_lane = l >> 2;       // 0..31
    const int out_i = l & 3;           // 0..3
    float sum = 0.0f;
    #pragma unroll
    for (int g = 0; g < KG; ++g) {
        int w = 2 * g + out_col_half;
        sum += partial[w][out_i][out_lane];
    }
    atomicAdd(&C[bn + col], sum);
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_baseline;
    cudaMemsetAsync(C, 0, N * sizeof(float), stream);
    const dim3 grid(N / BN, K_SPLITS);
    gemm_kernel<<<grid, THREADS, 0, stream>>>(A, B, C);
}
