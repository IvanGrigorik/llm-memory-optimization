
// Round 13: 224 blocks x 512 threads (128-column tiles, 16 k-lanes) so every block is resident with 2 blocks on most SMs; running-pointer addressing removes the per-load 64-bit multiplies.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gk {
constexpr int N = 28672, K = 8192;
constexpr int BN = 128, THREADS = 512, UNROLL = 8;
constexpr int COLS = BN / 8;                // threads per k-row segment (16 B each)
constexpr int KLANES = THREADS / COLS;      // independent k-lanes per block
constexpr int AN = UNROLL / 8;              // 16-B A chunks per thread per k-step
constexpr int KSTEP = KLANES * UNROLL;
constexpr int KV = N / 8;                   // uint4 per B row
constexpr int NB = N / BN;
constexpr int NIT = K / KSTEP;
static_assert(K % KSTEP == 0, "");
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

    float acc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;

    const uint4* bp = reinterpret_cast<const uint4*>(B) + (std::size_t)(ty * UNROLL) * KV + (bn / 8) + tx;
    const uint4* ap = reinterpret_cast<const uint4*>(A) + ty * AN;

#pragma unroll 1
    for (int it = 0; it < NIT; ++it) {
        uint4 v[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) v[u] = __ldcs(bp + (std::size_t)u * KV);
        uint4 a8[AN];
#pragma unroll
        for (int c = 0; c < AN; ++c) a8[c] = __ldg(ap + c);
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
            const __half2* h = reinterpret_cast<const __half2*>(&v[u]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(h[j]);
                acc[2 * j]     = fmaf(a, f.x, acc[2 * j]);
                acc[2 * j + 1] = fmaf(a, f.y, acc[2 * j + 1]);
            }
        }
        bp += (std::size_t)KSTEP * KV;
        ap += KLANES * AN;
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) red[ty][tx * 8 + j] = acc[j];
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
