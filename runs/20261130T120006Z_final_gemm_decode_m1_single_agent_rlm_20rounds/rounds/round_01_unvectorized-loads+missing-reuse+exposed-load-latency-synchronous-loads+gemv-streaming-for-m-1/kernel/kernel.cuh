
// M=1 (decode) GEMV-style streaming kernel: B (448 MiB) is streamed exactly once with 16-B
// vector loads; A (16 KiB) is staged in shared memory. Pure DRAM-bandwidth bound.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gk {
constexpr int N = 28672, K = 8192;          // only shape handled
constexpr int BN = 64, THREADS = 256, VEC = 8;
constexpr int COLS = BN / VEC;              // 8 threads per k-row (8 halves each)
constexpr int KLANES = THREADS / COLS;      // 32 independent k-lanes
constexpr int UNROLL = 4;                   // 4 in-flight 16-B loads per thread
constexpr int KSTEP = KLANES * UNROLL;      // 128
constexpr int KV = N / VEC;                 // uint4 per B row
constexpr int NB = N / BN;                  // 448 blocks
static_assert(K % KSTEP == 0, "");
}

__global__ void __launch_bounds__(gk::THREADS, 4) gemm_kernel(const __half* __restrict__ A,
                                                              const __half* __restrict__ B,
                                                              float* __restrict__ C) {
    using namespace gk;
    __shared__ __align__(16) unsigned char smem_raw[sizeof(__half) * K];
    __half* As = reinterpret_cast<__half*>(smem_raw);
    float (*red)[KLANES + 1] = reinterpret_cast<float (*)[KLANES + 1]>(smem_raw);

    const int tid = threadIdx.x;
    const int tx = tid % COLS;
    const int ty = tid / COLS;
    const int bn = blockIdx.x * BN;

    // stage A once per block (coalesced 16-B loads)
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
    const std::size_t koff = (std::size_t)ty * KV;

#pragma unroll 1
    for (int k0 = 0; k0 < K; k0 += KSTEP) {
        uint4 v[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u)
            v[u] = Bv[koff + (std::size_t)(k0 + u * KLANES) * KV + cbase];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) {
            const float a = __half2float(As[k0 + u * KLANES + ty]);
            const __half2* h = reinterpret_cast<const __half2*>(&v[u]);
#pragma unroll
            for (int j = 0; j < VEC / 2; ++j) {
                const float2 f = __half22float2(h[j]);
                acc[2 * j]     = fmaf(a, f.x, acc[2 * j]);
                acc[2 * j + 1] = fmaf(a, f.y, acc[2 * j + 1]);
            }
        }
    }

    __syncthreads();
#pragma unroll
    for (int j = 0; j < VEC; ++j) red[tx * VEC + j][ty] = acc[j];
    __syncthreads();
    if (tid < BN) {
        float s = 0.f;
#pragma unroll
        for (int t = 0; t < KLANES; ++t) s += red[tid][t];
        C[bn + tid] = s;
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    gemm_kernel<<<gk::NB, gk::THREADS, 0, stream>>>(A, B, C);
}
