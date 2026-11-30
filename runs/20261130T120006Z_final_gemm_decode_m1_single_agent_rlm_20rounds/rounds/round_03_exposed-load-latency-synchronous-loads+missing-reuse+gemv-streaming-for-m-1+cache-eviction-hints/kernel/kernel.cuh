
// Round 3: drop the shared-memory staging of A and the block-wide barriers entirely.
// Each thread reads its own 16-B chunk of A through the read-only path (the 4 lanes that share
// a chunk coalesce into the same sectors), and B is read with evict-first (__ldcs) hints so the
// 16 KiB A stays resident in L1 while 448 MiB of B streams past. Pure one-wave streaming kernel.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gk {
constexpr int N = 28672, K = 8192;
constexpr int BN = 64, THREADS = 256, VEC = 8;
constexpr int COLS = BN / VEC;              // 8 threads per 128-B row segment
constexpr int KLANES = THREADS / COLS;      // 32 k-lanes
constexpr int UNROLL = 8;                   // 8 consecutive k-rows per thread
constexpr int KSTEP = KLANES * UNROLL;      // 256
constexpr int KV = N / VEC;                 // uint4 per B row
constexpr int KA = K / VEC;                 // uint4 per A row
constexpr int NB = N / BN;                  // 448 blocks (all resident: one wave)
static_assert(K % KSTEP == 0, "");
}

__global__ void __launch_bounds__(gk::THREADS) gemm_kernel(const __half* __restrict__ A,
                                                           const __half* __restrict__ B,
                                                           float* __restrict__ C) {
    using namespace gk;
    __shared__ float red[KLANES][BN];

    const int tid = threadIdx.x;
    const int tx = tid % COLS;
    const int ty = tid / COLS;
    const int bn = blockIdx.x * BN;

    float acc[VEC];
#pragma unroll
    for (int j = 0; j < VEC; ++j) acc[j] = 0.f;

    const uint4* __restrict__ Bv = reinterpret_cast<const uint4*>(B);
    const uint4* __restrict__ Av = reinterpret_cast<const uint4*>(A);
    const std::size_t cbase = (std::size_t)(bn / VEC) + tx;
    const std::size_t koff = (std::size_t)(ty * UNROLL) * KV;
    const int krow = ty;                    // A chunk index inside a k-step

#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += KSTEP) {
        uint4 v[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)
            v[u] = __ldcs(&Bv[koff + (std::size_t)(k0 + u) * KV + cbase]);
        const uint4 a8 = __ldg(&Av[(k0 / UNROLL) + krow]);
        const __half2* ah = reinterpret_cast<const __half2*>(&a8);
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
            for (int j = 0; j < VEC / 2; ++j) {
                const float2 f = __half22float2(h[j]);
                acc[2 * j]     = fmaf(a, f.x, acc[2 * j]);
                acc[2 * j + 1] = fmaf(a, f.y, acc[2 * j + 1]);
            }
        }
    }

#pragma unroll
    for (int j = 0; j < VEC; ++j) red[ty][tx * VEC + j] = acc[j];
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
