
// Round 11: 256-column tiles, 1024 threads per block (32 warps) on 112 SMs: twice the warps per SM of the best round while keeping 8 loads in flight per thread.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gk {
constexpr int N = 28672, K = 8192;
constexpr int BN = 256, THREADS = 1024, CG = 1, UNROLL = 8;
constexpr int COLS = BN / (CG * 8);         // threads covering one row segment
constexpr int KLANES = THREADS / COLS;      // independent k-lanes per block
constexpr int AN = UNROLL / 8;              // 16-B A chunks per thread per k-step
constexpr int KSTEP = KLANES * UNROLL;
constexpr int KV = N / 8;                   // uint4 per B row
constexpr int NB = N / BN;
static_assert(K % KSTEP == 0, "");
static_assert(KLANES * UNROLL * CG * 8 == KSTEP * CG * 8, "");
}

__global__ void __launch_bounds__(gk::THREADS) gemm_kernel(const __half* __restrict__ A,
                                                           const __half* __restrict__ B,
                                                           float* __restrict__ C) {
    using namespace gk;
    __shared__ float red[KLANES][BN + 1];

    const int tid = threadIdx.x;
    const int tx = tid % COLS;
    const int ty = tid / COLS;
    const int bn = blockIdx.x * BN;

    float acc[CG][8];
#pragma unroll
    for (int c = 0; c < CG; ++c)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[c][j] = 0.f;

    const uint4* __restrict__ Bv = reinterpret_cast<const uint4*>(B);
    const uint4* __restrict__ Av = reinterpret_cast<const uint4*>(A);
    const std::size_t cbase = (std::size_t)(bn / 8) + tx;
    const std::size_t koff = (std::size_t)(ty * UNROLL) * KV;

#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += KSTEP) {
        uint4 v[CG][UNROLL];
#pragma unroll
        for (int c = 0; c < CG; ++c)
#pragma unroll
            for (int u = 0; u < UNROLL; ++u)
                v[c][u] = __ldcs(&Bv[koff + (std::size_t)(k0 + u) * KV + cbase + c * COLS]);
        uint4 a8[AN];
#pragma unroll
        for (int c = 0; c < AN; ++c) a8[c] = __ldg(&Av[(k0 / 8) + ty * AN + c]);
        const __half2* ah = reinterpret_cast<const __half2*>(a8);
        float af[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const float2 f = __half22float2(ah[u >> 1]);
            af[u] = (u & 1) ? f.y : f.x;
        }
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const float a = af[u];
#pragma unroll
            for (int c = 0; c < CG; ++c) {
                const __half2* h = reinterpret_cast<const __half2*>(&v[c][u]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __half22float2(h[j]);
                    acc[c][2 * j]     = fmaf(a, f.x, acc[c][2 * j]);
                    acc[c][2 * j + 1] = fmaf(a, f.y, acc[c][2 * j + 1]);
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < CG; ++c)
#pragma unroll
        for (int j = 0; j < 8; ++j) red[ty][(tx + c * COLS) * 8 + j] = acc[c][j];
    __syncthreads();
    if (tid < BN) {
        float s = 0.f;
#pragma unroll
        for (int t = 0; t < KLANES; ++t) s += red[t][tid];
        C[bn + tid] = s;
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    gemm_kernel<<<gk::NB, gk::THREADS, 0, stream>>>(A, B, C);
}
