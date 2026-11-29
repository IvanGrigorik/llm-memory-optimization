
// W4A16 GEMM: y[m][n] = x[m][k] * W[n][k], W = (nib - 8) * scale per 128-group.
// Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;   // weights per scale along k

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    if (n > 0 && k > 0) {
        cudaMemcpyAsync(packed_w, qweight, static_cast<std::size_t>(n) * (k / 8) * sizeof(unsigned int),
                        cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(packed_s, scales, static_cast<std::size_t>(n) * (k / W4_GROUP) * sizeof(__half),
                        cudaMemcpyDeviceToDevice, stream);
    }
}

// 256 threads = 256 columns, one column per thread, 8 rows with 8 FP32 accumulators.
// Coalesced 16 B weight loads: lanes 0..15 of a warp cover one column's 16 words of a 128-weight
// group, so a warp streams two columns' 64 B with full sectors; threads read their own column back
// from shared (transpose), which makes the strided per-column walk disappear.
// Codes stay unsigned (nib & 7); the passive high bit becomes -8 via the per-group bias, so with
// A = 2x + 16 on the 1/16 grid:  sum 2*x*w = dp4a(A, code) - 8*sum(A)   (exact in int32).
constexpr int THREADS = 256;

__global__ __launch_bounds__(THREADS) void w4a16_gemm_kernel(const __half* __restrict__ x,
                                                            const __half2* __restrict__ xin,
                                                            const unsigned int* __restrict__ qweight,
                                                            const __half* __restrict__ scales, __half* __restrict__ y,
                                                            int m, int n, int k) {
    const int lane = threadIdx.x & 127;                 // column lane inside the block
    const int col = blockIdx.x * THREADS + lane;
    const int r0 = blockIdx.y * 8;
    __shared__ unsigned int sw[16][THREADS];            // [word of one 128-weight group][column]
    __shared__ unsigned short sx[8][128];               // 2x+16 of one 128-weight group, 8 rows

    const int W = k / 8;                                // words per column
    const int G = k / W4_GROUP;                         // scale groups per column
    const int nrow = (r0 + 8 < m) ? 8 : (m - r0);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    const unsigned int* xw = reinterpret_cast<const unsigned int*>(xin);

    for (int g = 0; g < k / W4_GROUP; ++g) {
        const int wbase = g * 16;
        // stage one 128-weight group of this block's columns: 16 B per thread, column-contiguous
        if (col < n) {
            const unsigned int* src = qweight + static_cast<std::size_t>(col) * W + wbase;
            if (wbase + 15 < W) {
                const uint4 v = *reinterpret_cast<const uint4*>(src);
                sw[0][lane] = v.x;
                sw[1][lane] = v.y;
                sw[2][lane] = v.z;
                sw[3][lane] = v.w;
                const uint4 v1 = *reinterpret_cast<const uint4*>(src + 4);
                sw[4][lane] = v1.x;
                sw[5][lane] = v1.y;
                sw[6][lane] = v1.z;
                sw[7][lane] = v1.w;
                const uint4 v2 = *reinterpret_cast<const uint4*>(src + 8);
                sw[8][lane] = v2.x;
                sw[9][lane] = v2.y;
                sw[10][lane] = v2.z;
                sw[11][lane] = v2.w;
                const uint4 v3 = *reinterpret_cast<const uint4*>(src + 12);
                sw[12][lane] = v3.x;
                sw[13][lane] = v3.y;
                sw[14][lane] = v3.z;
                sw[15][lane] = v3.w;
            }
        }
        // stage 2x+16 for this group's 128 activations of the block's rows: 16 B per thread
        {
            const int tot = nrow * 32;                  // 8 rows x 128 weights / 4 per uint
            for (int s = threadIdx.x; s < tot; s += THREADS) {
                const int row = s >> 5;
                const int off = (s & 31) * 4 + wbase * 4;   // uint index in the row
                const unsigned int* src = xw + (static_cast<std::size_t>(r0 + row) * (k / 2) + off) / 2;
                const unsigned int v0 = src[0], v1 = src[1];
                unsigned short* dst = &sx[row][0] + (s & 31) * 8;
                dst[0] = static_cast<unsigned short>(v0 & 0xffffu);
                dst[1] = static_cast<unsigned short>(v0 >> 16);
                dst[2] = static_cast<unsigned short>(v1 & 0xffffu);
                dst[3] = static_cast<unsigned short>(v1 >> 16);
                const unsigned int v2 = src[2], v3 = src[3];
                dst[4] = static_cast<unsigned short>(v2 & 0xffffu);
                dst[5] = static_cast<unsigned short>(v2 >> 16);
                dst[6] = static_cast<unsigned short>(v3 & 0xffffu);
                dst[7] = static_cast<unsigned short>(v3 >> 16);
            }
        }
        __syncthreads();
        if (col < n) {
            const float s0 = __half2float(scales[static_cast<std::size_t>(col) * G + g]);
            unsigned int lam[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) lam[j] = sw[j][lane];
            const int ng = (wbase + 32 <= W) ? 4 : (W - wbase + 31) >> 5;
#pragma unroll 1
            for (int q = 0; q < 4; ++q) {
                if (q >= ng) break;
                const unsigned int negv = ((lam[4 * q] >> 7) & 0x01010101u) * 0x7fu;
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r >= nrow) break;
                    const unsigned short* ar = &sx[r][0] + q * 32;
                    const int a0 = static_cast<int>(static_cast<unsigned>(ar[0]) | (static_cast<unsigned>(ar[1]) << 16));
                    const int a1 = static_cast<int>(static_cast<unsigned>(ar[2]) | (static_cast<unsigned>(ar[3]) << 16));
                    const int a2 = static_cast<int>(static_cast<unsigned>(ar[4]) | (static_cast<unsigned>(ar[5]) << 16));
                    const int a3 = static_cast<int>(static_cast<unsigned>(ar[6]) | (static_cast<unsigned>(ar[7]) << 16));
                    int t = 0, u = 0, d;
                    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a0), "r"(lam[4 * q + 0]), "r"(0)); t += d;
                    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a0), "r"(negv), "r"(0)); u += d;
                    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a1), "r"(lam[4 * q + 1]), "r"(0)); t += d;
                    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a1), "r"(negv), "r"(0)); u += d;
                    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a2), "r"(lam[4 * q + 2]), "r"(0)); t += d;
                    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a2), "r"(negv), "r"(0)); u += d;
                    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a3), "r"(lam[4 * q + 3]), "r"(0)); t += d;
                    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a3), "r"(negv), "r"(0)); u += d;
                    const int b = __vadd2(__vadd2(a0, a1), __vadd2(a2, a3));
                    const int xs4 = (b & 0xffff) + ((b >> 16) & 0xffff);
                    const float term = (static_cast<float>(t) - 8.0f * static_cast<float>(xs4)) * s0;
                    switch (r) {
                        case 0: acc0 += term; break;
                        case 1: acc1 += term; break;
                        case 2: acc2 += term; break;
                        case 3: acc3 += term; break;
                        case 4: acc4 += term; break;
                        case 5: acc5 += term; break;
                        case 6: acc6 += term; break;
                        default: acc7 += term; break;
                    }
                }
            }
        }
        __syncthreads();
    }

    float sm8 = acc0 + acc1 + acc2 + acc3 + acc4 + acc5 + acc6 + acc7;
    (void)sm8;
    if (col < n && r0 < m) {
        __half* yrow = y + static_cast<std::size_t>(r0) * n + col;
        yrow[0] = __float2half_rn(acc0);
        if (r0 + 1 < m) yrow[n] = __float2half_rn(acc1);
        if (r0 + 2 < m) yrow[2 * n] = __float2half_rn(acc2);
        if (r0 + 3 < m) yrow[3 * n] = __float2half_rn(acc3);
        if (r0 + 4 < m) yrow[4 * n] = __float2half_rn(acc4);
        if (r0 + 5 < m) yrow[5 * n] = __float2half_rn(acc5);
        if (r0 + 6 < m) yrow[6 * n] = __float2half_rn(acc6);
        if (r0 + 7 < m) yrow[7 * n] = __float2half_rn(acc7);
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + THREADS - 1) / THREADS, (m + 7) / 8);
    w4a16_gemm_kernel<<<grid, THREADS, 0, stream>>>(x, reinterpret_cast<const __half2*>(x), packed_w, packed_s, y, m,
                                                    n, k);
}
