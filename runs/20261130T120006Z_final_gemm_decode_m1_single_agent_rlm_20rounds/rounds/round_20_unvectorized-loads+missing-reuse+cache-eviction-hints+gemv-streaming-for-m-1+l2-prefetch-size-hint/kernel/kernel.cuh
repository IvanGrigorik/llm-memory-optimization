
// Round 20: best mapping with an explicit 256-B L2 prefetch-size hint on the streaming B loads.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gk {
constexpr int N = 28672, K = 8192;
constexpr int BN = 256, THREADS = 512, UNROLL = 8;
constexpr int COLS = BN / 8;
constexpr int KLANES = THREADS / COLS;
constexpr int AN = UNROLL / 8;
constexpr int KSTEP = KLANES * UNROLL;
constexpr int KV = N / 8;
constexpr int NB = N / BN;
constexpr int NIT = K / KSTEP;
static_assert(K % KSTEP == 0, "");
}

// streaming 16-B load with an explicit L2 prefetch-size hint (no reuse of B: read once)
__device__ __forceinline__ uint4 ldcs_l2(const uint4* p) {
    uint4 r;
    asm volatile("ld.global.cs.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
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

    const uint4* __restrict__ Bv = reinterpret_cast<const uint4*>(B);
    const uint4* __restrict__ Av = reinterpret_cast<const uint4*>(A);
    const uint4* bbase = Bv + (std::size_t)(ty * UNROLL) * KV + (bn / 8) + tx;
    const uint4* abase = Av + ty * AN;

#pragma unroll 1
    for (int it = 0; it < NIT; ++it) {
        const uint4* bp = bbase + (std::size_t)it * (KSTEP * KV);
        const uint4* ap = abase + it * (KLANES * AN);
        uint4 v[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; ++u) v[u] = ldcs_l2(bp + (std::size_t)u * KV);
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
