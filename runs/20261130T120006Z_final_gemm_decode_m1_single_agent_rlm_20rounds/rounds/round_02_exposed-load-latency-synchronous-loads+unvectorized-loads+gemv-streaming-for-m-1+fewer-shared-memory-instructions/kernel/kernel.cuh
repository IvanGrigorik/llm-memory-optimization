
// Round 2: same GEMV streaming structure, but each thread now owns 8 *consecutive* k-rows so
// the 8 A values come from one 16-B LDS.128 (8x fewer shared-memory instructions, cutting the
// MIO/LSU queue pressure seen in the profile). UNROLL=8 keeps 8 16-B global loads in flight.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gk {
constexpr int N = 28672, K = 8192;
constexpr int BN = 64, THREADS = 256, VEC = 8;
constexpr int COLS = BN / VEC;              // 8 threads cover a 128-B row segment
constexpr int KLANES = THREADS / COLS;      // 32 k-lanes
constexpr int UNROLL = 8;                   // 8 consecutive rows per thread
constexpr int KSTEP = KLANES * UNROLL;      // 256
constexpr int KV = N / VEC;                 // uint4 per B row
constexpr int NB = N / BN;                  // 448 blocks
static_assert(K % KSTEP == 0, "");
}

__global__ void __launch_bounds__(gk::THREADS) gemm_kernel(const __half* __restrict__ A,
                                                           const __half* __restrict__ B,
                                                           float* __restrict__ C) {
    using namespace gk;
    __shared__ __align__(16) __half As[K];
    __shared__ float red[KLANES][BN];

    const int tid = threadIdx.x;
    const int tx = tid % COLS;
    const int ty = tid / COLS;
    const int bn = blockIdx.x * BN;

    const uint4* Av = reinterpret_cast<const uint4*>(A);
    uint4* Asv = reinterpret_cast<uint4*>(As);
#pragma unroll
    for (int i = 0; i < K / VEC / THREADS; ++i) Asv[tid + i * THREADS] = Av[tid + i * THREADS];
    __syncthreads();

    float acc[VEC];
#pragma unroll
    for (int j = 0; j < VEC; ++j) acc[j] = 0.f;

    const uint4* Bv = reinterpret_cast<const uint4*>(B);
    const std::size_t cbase = (std::size_t)(bn / VEC) + tx;
    const int krow = ty * UNROLL;               // this thread's first row inside the k-step
    const std::size_t koff = (std::size_t)krow * KV;

#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += KSTEP) {
        uint4 v[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)
            v[u] = Bv[koff + (std::size_t)(k0 + u) * KV + cbase];
        const uint4 a8 = *reinterpret_cast<const uint4*>(&As[k0 + krow]);   // 8 A values, one LDS.128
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
