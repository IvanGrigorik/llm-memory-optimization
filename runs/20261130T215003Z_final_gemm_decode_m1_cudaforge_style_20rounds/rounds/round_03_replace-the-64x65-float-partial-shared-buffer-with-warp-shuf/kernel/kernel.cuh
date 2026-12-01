#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace gemm_baseline {
constexpr int M = 1, N = 28672, K = 8192;
constexpr int BN = 64;
constexpr int THREADS = 512;
constexpr int KG = 64;
constexpr int K_PER_KG = K / KG;                 // 128
constexpr int COLS_PER_THREAD = 8;
constexpr int THREADS_PER_KG = BN / COLS_PER_THREAD; // 8
constexpr int PARTIAL_STRIDE = BN + 1;           // 65
constexpr int AS_STRIDE = K_PER_KG / 2 + 1;      // 65 half2 per kg
constexpr int WARPS = THREADS / 32;              // 16
}  // namespace gemm_baseline

__global__ void __launch_bounds__(512, 3) gemm_kernel(const __half* __restrict__ A,
                                                      const __half* __restrict__ B,
                                                      float* __restrict__ C) {
    using namespace gemm_baseline;

    __shared__ __align__(16) __half2 As2[KG][AS_STRIDE];
    __shared__ __align__(16) float partial[WARPS][BN];

    const int tid = threadIdx.x;
    const int kg = tid >> 3;          // 0..63
    const int col_group = tid & 7;    // 0..7
    const int col_base = col_group * COLS_PER_THREAD;
    const int bn = blockIdx.x * BN;

    // Load A row into padded shared memory, vectorized as half2.
    const __half2* A2 = reinterpret_cast<const __half2*>(A);
    for (int i = tid; i < K / 2; i += THREADS) {
        const int g = i >> 6;         // i / (K_PER_KG / 2) = i / 64
        const int s2 = i & 63;        // i % 64
        As2[g][s2] = A2[i];
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    const int k_start = kg * K_PER_KG;
    const int b_col = bn + col_base;
    int half2_idx = 0;

    #define ACCUM8(raw, a) do { \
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
    for (int step = 0; step < K_PER_KG; step += 4) {
        const __half* p = B + (k_start + step) * N + b_col;

        // Issue four independent 128-bit B loads before any FMAs.
        uint4 r0 = *reinterpret_cast<const uint4*>(p);
        p += N;
        uint4 r1 = *reinterpret_cast<const uint4*>(p);
        p += N;
        uint4 r2 = *reinterpret_cast<const uint4*>(p);
        p += N;
        uint4 r3 = *reinterpret_cast<const uint4*>(p);

        const __half2 a01 = As2[kg][half2_idx];
        const __half2 a23 = As2[kg][half2_idx + 1];
        half2_idx += 2;

        float a = __half2float(a01.x);
        ACCUM8(r0, a);
        a = __half2float(a01.y);
        ACCUM8(r1, a);
        a = __half2float(a23.x);
        ACCUM8(r2, a);
        a = __half2float(a23.y);
        ACCUM8(r3, a);
    }
    #undef ACCUM8

    // Reduce the four same-col_group lanes within each warp.
    acc0 += __shfl_down_sync(0xffffffff, acc0, 16);
    acc1 += __shfl_down_sync(0xffffffff, acc1, 16);
    acc2 += __shfl_down_sync(0xffffffff, acc2, 16);
    acc3 += __shfl_down_sync(0xffffffff, acc3, 16);
    acc4 += __shfl_down_sync(0xffffffff, acc4, 16);
    acc5 += __shfl_down_sync(0xffffffff, acc5, 16);
    acc6 += __shfl_down_sync(0xffffffff, acc6, 16);
    acc7 += __shfl_down_sync(0xffffffff, acc7, 16);

    acc0 += __shfl_down_sync(0xffffffff, acc0, 8);
    acc1 += __shfl_down_sync(0xffffffff, acc1, 8);
    acc2 += __shfl_down_sync(0xffffffff, acc2, 8);
    acc3 += __shfl_down_sync(0xffffffff, acc3, 8);
    acc4 += __shfl_down_sync(0xffffffff, acc4, 8);
    acc5 += __shfl_down_sync(0xffffffff, acc5, 8);
    acc6 += __shfl_down_sync(0xffffffff, acc6, 8);
    acc7 += __shfl_down_sync(0xffffffff, acc7, 8);

    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (lane < 8) {
        const int cbase = lane * COLS_PER_THREAD;
        partial[warp][cbase + 0] = acc0;
        partial[warp][cbase + 1] = acc1;
        partial[warp][cbase + 2] = acc2;
        partial[warp][cbase + 3] = acc3;
        partial[warp][cbase + 4] = acc4;
        partial[warp][cbase + 5] = acc5;
        partial[warp][cbase + 6] = acc6;
        partial[warp][cbase + 7] = acc7;
    }
    __syncthreads();

    if (tid < BN) {
        const int col = tid;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; w += 4) {
            s0 += partial[w + 0][col];
            s1 += partial[w + 1][col];
            s2 += partial[w + 2][col];
            s3 += partial[w + 3][col];
        }
        C[bn + col] = (s0 + s1) + (s2 + s3);
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_baseline;
    const dim3 grid(N / BN);
    gemm_kernel<<<grid, THREADS, 0, stream>>>(A, B, C);
}
