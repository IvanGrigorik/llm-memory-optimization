
// W4A16 GEMM for m = 64, n = 11008, k = 4096.
// One block per 64 columns (172 blocks), 256 threads, static shared memory only.
// Per 128-wide k group (one scale group) the x tile and the decoded fp16 integer weights
// are staged in shared memory; each thread owns a 4x4 register tile and accumulates in fp32.
// The fp16 scale of the group is applied in fp32 when the group is closed.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

constexpr int W4_GROUP = 128;

namespace w4 {
constexpr int BM = 64;         // rows (all of m)
constexpr int BN = 64;         // columns per block
constexpr int KC = 128;        // k per group
constexpr int SA = 136;        // 128 k halves + 8 pad
constexpr int SW = 136;
constexpr int NTHREADS = 256;
constexpr int RPT = 4;         // rows per thread
constexpr int CPT = 4;         // columns per thread
}  // namespace w4

__global__ void __launch_bounds__(w4::NTHREADS)
w4a16_gemm_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ pw,
                  const __half* __restrict__ ps, __half* __restrict__ y, int m, int n, int k) {
    __shared__ __half As[w4::BM * w4::SA];
    __shared__ __half Ws[w4::BN * w4::SW];

    const int tid = threadIdx.x;
    const int n0 = blockIdx.x * w4::BN;
    const int ng = k / W4_GROUP;
    const int kw = k / 8;
    const int rg = tid >> 4;   // 0..15 -> rows 4*rg .. 4*rg+3
    const int cg = tid & 15;   // 0..15 -> columns cg, cg+16, cg+32, cg+48

    float acc[w4::RPT][w4::CPT];
    float gacc[w4::RPT][w4::CPT];
#pragma unroll
    for (int i = 0; i < w4::RPT; ++i)
#pragma unroll
        for (int j = 0; j < w4::CPT; ++j) { acc[i][j] = 0.f; gacc[i][j] = 0.f; }

    for (int g = 0; g < ng; ++g) {
        const int kc0 = g * w4::KC;
        // stage the x tile: 256 chunks of 16 B, one per thread
        {
            // 64 rows x 16 chunks of 16 B = 1024 chunks, four per thread
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int c = tid + q * w4::NTHREADS;
                const int row = c >> 4;
                const int coff = (c & 15) * 8;
                const int src = kc0 + coff;
                const int rem = k - src;
                __half* d = As + row * w4::SA + coff;
                if (row < m && rem >= 8) {
                    *reinterpret_cast<uint4*>(d) = *reinterpret_cast<const uint4*>(x + (std::size_t)row * k + src);
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        d[e] = (row < m && rem > e) ? x[(std::size_t)row * k + src + e]
                                                    : __ushort_as_half((unsigned short)0);
                }
            }
        }
        // decode the weight tile: 64 columns x 16 words, four words per thread
        {
            const int col = tid >> 2;
            const int wo0 = (tid & 3) * 4;
            const int colg = n0 + col;
            const bool cok = (colg < n);
            const int base = kc0 / 8;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int wo = wo0 + q;
                const unsigned int w = (cok && base + wo < kw) ? pw[(std::size_t)colg * kw + base + wo] : 0u;
                __half2 h[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int v0 = (int)((w >> (8 * j)) & 15u) - 8;       // nibble 2j, biased by 8
                    const int v1 = (int)((w >> (8 * j + 4)) & 15u) - 8;   // nibble 2j+1
                    h[j] = __halves2half2(__int2half_rn(v0), __int2half_rn(v1));
                }
                __half2* dp = reinterpret_cast<__half2*>(Ws + col * w4::SW + wo * 8);
                dp[0] = h[0]; dp[1] = h[1]; dp[2] = h[2]; dp[3] = h[3];
            }
        }
        __syncthreads();

#pragma unroll 4
        for (int kc = 0; kc < w4::KC; kc += 2) {
            float2 xf[w4::RPT];
            float2 wf[w4::CPT];
#pragma unroll
            for (int i = 0; i < w4::RPT; ++i)
                xf[i] = __half22float2(*reinterpret_cast<const __half2*>(As + (w4::RPT * rg + i) * w4::SA + kc));
#pragma unroll
            for (int j = 0; j < w4::CPT; ++j)
                wf[j] = __half22float2(*reinterpret_cast<const __half2*>(Ws + (cg + 16 * j) * w4::SW + kc));
#pragma unroll
            for (int i = 0; i < w4::RPT; ++i)
#pragma unroll
                for (int j = 0; j < w4::CPT; ++j) {
                    gacc[i][j] = fmaf(xf[i].x, wf[j].x, gacc[i][j]);
                    gacc[i][j] = fmaf(xf[i].y, wf[j].y, gacc[i][j]);
                }
        }
        __syncthreads();

        float sc[w4::CPT];
#pragma unroll
        for (int j = 0; j < w4::CPT; ++j) {
            const int colg = n0 + cg + 16 * j;
            sc[j] = (colg < n) ? __half2float(ps[(std::size_t)colg * ng + g]) : 0.f;
        }
#pragma unroll
        for (int i = 0; i < w4::RPT; ++i)
#pragma unroll
            for (int j = 0; j < w4::CPT; ++j) {
                acc[i][j] = fmaf(sc[j], gacc[i][j], acc[i][j]);
                gacc[i][j] = 0.f;
            }
    }

#pragma unroll
    for (int i = 0; i < w4::RPT; ++i) {
        const int row = w4::RPT * rg + i;
        if (row < m) {
#pragma unroll
            for (int j = 0; j < w4::CPT; ++j) {
                const int col = n0 + cg + 16 * j;
                if (col < n) y[(std::size_t)row * n + col] = __float2half_rn(acc[i][j]);
            }
        }
    }
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    cudaMemcpyAsync(packed_w, qweight, static_cast<std::size_t>(n) * (k / 8) * sizeof(unsigned int),
                    cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(packed_s, scales, static_cast<std::size_t>(n) * (k / W4_GROUP) * sizeof(__half),
                    cudaMemcpyDeviceToDevice, stream);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + w4::BN - 1) / w4::BN, 1, 1);
    w4a16_gemm_kernel<<<grid, w4::NTHREADS, 0, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
