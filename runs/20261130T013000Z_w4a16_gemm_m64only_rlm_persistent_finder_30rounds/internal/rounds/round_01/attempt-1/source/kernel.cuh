
// W4A16 GEMM (4-bit weights, FP16 activations, FP16 output), tiled so that each
// packed weight is read from DRAM once and reused for all 64 rows of x.
// Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k

// qweight is [n][k/8] uint32, nibble j of word w holding weight k = 8w + j;
// weight = (nibble - 8) * scales[col][k / 128].
// Called once before any launch, untimed. Writes the weights and scales used by launch_w4a16_gemm.
inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    cudaMemcpyAsync(packed_w, qweight, static_cast<std::size_t>(n) * (k / 8) * sizeof(unsigned int),
                    cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(packed_s, scales, static_cast<std::size_t>(n) * (k / W4_GROUP) * sizeof(__half),
                    cudaMemcpyDeviceToDevice, stream);
}

// ---------------------------------------------------------------------------
// Fast path tiling: block = all 64 rows x 32 columns, 64 threads, thread tile
// 8 rows x 4 cols (32 fp32 accumulators), k stage KC = 64, register prefetch.
//   tc = tid & 7  -> columns c0 = 4*tc (0..28)
//   ty = tid >> 3 -> rows    r0 = 8*ty (0..56)
//   sw stores the dequantized weights with the scale already folded in.
// ---------------------------------------------------------------------------
namespace w4k {
constexpr int BM = 64;    // rows per block (whole m)
constexpr int BN = 32;    // columns per block
constexpr int KC = 64;    // k per stage
constexpr int NT = 64;    // threads per block (8 row groups x 8 col groups)
constexpr int SXP = 68;   // sx row stride in floats: 16B aligned, 128-bit loads conflict free
constexpr int SWP = 36;   // sw row stride in floats
constexpr int SGP = 33;   // scale row stride in halves

__device__ __forceinline__ float h2f_lo(unsigned int v) {
    return __half2float(__ushort_as_half((unsigned short)(v & 0xffffu)));
}
__device__ __forceinline__ float h2f_hi(unsigned int v) {
    return __half2float(__ushort_as_half((unsigned short)(v >> 16)));
}
}  // namespace w4k

__global__ void __launch_bounds__(w4k::NT) w4a16_gemm_kernel(const __half* __restrict__ x,
                                                             const unsigned int* __restrict__ packed_w,
                                                             const __half* __restrict__ packed_s,
                                                             __half* __restrict__ y, int m, int n, int k) {
    using namespace w4k;
    __shared__ float sx[BM][SXP];    // [row][kk]  x widened to fp32
    __shared__ float sw[KC][SWP];    // [kk][col]  dequantized weights
    __shared__ __half ss[BN][SGP];   // [col][group] raw scales

    const int t = threadIdx.x;
    const int tc = t & 7;
    const int ty = t >> 3;
    const int r0 = ty * 8;
    const int c0 = tc * 4;
    const int col0 = blockIdx.x * BN;
    const int ngrp = k / W4_GROUP;
    const int kwords = k / 8;
    const int NC = k / KC;
    const int wcol = t & 31;  // weight column handled by this thread in a stage
    const int wq = t >> 5;    // 0..1 -> k = 32*wq .. 32*wq+31 inside the stage

    // stage all per-column scales once per block (2 KiB), so the stage loop
    // never issues a 2-byte strided global read
    for (int idx = t; idx < BN * ngrp; idx += NT) {
        const int col = idx / ngrp;
        const int g = idx - col * ngrp;
        ss[col][g] = packed_s[(std::size_t)(col0 + col) * ngrp + g];
    }

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[j][i] = 0.f;

    unsigned int px[16][2];  // 16 x 4 halves of x, one stage
    unsigned int pw[4];      // 4 words = 32 nibbles of one column

    // prologue: fetch stage 0
    {
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int e = t + NT * i;
            const int row = e >> 4;
            const int vec = e & 15;
            if (row < m) {
                const uint2 v = *(const uint2*)(x + (std::size_t)row * k + vec * 4);
                px[i][0] = v.x;
                px[i][1] = v.y;
            } else {
                px[i][0] = 0u;
                px[i][1] = 0u;
            }
        }
        const uint4 v = *(const uint4*)(packed_w + (std::size_t)(col0 + wcol) * kwords + 4 * wq);
        pw[0] = v.x;
        pw[1] = v.y;
        pw[2] = v.z;
        pw[3] = v.w;
    }

    for (int kc = 0; kc < NC; ++kc) {
        const int k0 = kc * KC;
        __syncthreads();
        // --- weights: dequantize + fold scale (exact: small int times fp16 value) ---
        const float scale = __half2float(ss[wcol][k0 / W4_GROUP]);
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const unsigned int wd = pw[wi];
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const float qv = (float)((int)((wd >> (4 * b)) & 15u) - 8);
                sw[32 * wq + 8 * wi + b][wcol] = qv * scale;
            }
        }
        // --- x: widen the prefetched halves into fp32 ---
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int e = t + NT * i;
            const int row = e >> 4;
            const int vec = e & 15;
            *(float4*)&sx[row][vec * 4] = make_float4(h2f_lo(px[i][0]), h2f_hi(px[i][0]), h2f_lo(px[i][1]),
                                                     h2f_hi(px[i][1]));
        }
        __syncthreads();
        // --- issue the next stage's global loads; the k loop below covers their latency ---
        if (kc + 1 < NC) {
            const int kn = (kc + 1) * KC;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int e = t + NT * i;
                const int row = e >> 4;
                const int vec = e & 15;
                if (row < m) {
                    const uint2 v = *(const uint2*)(x + (std::size_t)row * k + kn + vec * 4);
                    px[i][0] = v.x;
                    px[i][1] = v.y;
                }
            }
            const uint4 v = *(const uint4*)(packed_w + (std::size_t)(col0 + wcol) * kwords + kn / 8 + 4 * wq);
            pw[0] = v.x;
            pw[1] = v.y;
            pw[2] = v.z;
            pw[3] = v.w;
        }
        // --- 64 k of compute, 4 k per step ---
#pragma unroll 1
        for (int kb = 0; kb < KC; kb += 4) {
            float4 xv[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) xv[j] = *(const float4*)&sx[r0 + j][kb];
            float4 wv[4];
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) wv[q4] = *(const float4*)&sw[kb + q4][c0];
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float xs =
                        q4 == 0 ? xv[j].x : (q4 == 1 ? xv[j].y : (q4 == 2 ? xv[j].z : xv[j].w));
                    const float4 w4 = wv[q4];
                    acc[j][0] = fmaf(xs, w4.x, acc[j][0]);
                    acc[j][1] = fmaf(xs, w4.y, acc[j][1]);
                    acc[j][2] = fmaf(xs, w4.z, acc[j][2]);
                    acc[j][3] = fmaf(xs, w4.w, acc[j][3]);
                }
            }
        }
    }

    // --- epilogue: one fp16 rounding per output, 8 B stores ---
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int r = r0 + j;
        if (r < m) {
            __half2* dst = (__half2*)(y + (std::size_t)r * n + col0 + c0);
            dst[0] = __floats2half2_rn(acc[j][0], acc[j][1]);
            dst[1] = __floats2half2_rn(acc[j][2], acc[j][3]);
        }
    }
}

// Generic fallback: keeps every shape working (one thread per output column).
__global__ void w4a16_gemm_fallback_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ qweight,
                                           const __half* __restrict__ scales, __half* __restrict__ y, int n, int k) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (col >= n) return;
    const unsigned int* w = qweight + static_cast<std::size_t>(col) * (k / 8);
    const __half* s = scales + static_cast<std::size_t>(col) * (k / W4_GROUP);
    const __half* xr = x + static_cast<std::size_t>(row) * k;
    float sum = 0.0f;
    for (int word = 0; word < k / 8; ++word) {
        const unsigned int packed = w[word];
        const float scale = __half2float(s[word * 8 / W4_GROUP]);
        for (int j = 0; j < 8; ++j) {
            const float weight = static_cast<float>(static_cast<int>((packed >> (4 * j)) & 15u) - 8) * scale;
            sum += __half2float(xr[word * 8 + j]) * weight;
        }
    }
    y[static_cast<std::size_t>(row) * n + col] = __float2half_rn(sum);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    if (m > 0 && m <= w4k::BM && (n % w4k::BN) == 0 && (k % W4_GROUP) == 0 && k >= w4k::KC &&
        (k / W4_GROUP) < w4k::SGP) {
        w4a16_gemm_kernel<<<n / w4k::BN, w4k::NT, 0, stream>>>(x, packed_w, packed_s, y, m, n, k);
    } else {
        const dim3 grid((n + 255) / 256, m);
        w4a16_gemm_fallback_kernel<<<grid, 256, 0, stream>>>(x, packed_w, packed_s, y, n, k);
    }
}
