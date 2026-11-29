
// W4A16 GEMM: y[m][n] = x[m][k] * W[n][k], W = (nib - 8) * scale per 128-group.
// Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;   // weights per scale along k
constexpr int COLS = 256;       // columns per block
constexpr int ROWS = 8;         // rows per block (two halves of 4)
constexpr int THREADS = 256;
constexpr int MOS = 4;          // 128-weight groups staged per pass

// Word layout per 128-weight group (16 words): gg = word/4, j = word%4 holds kk = 32*gg + 4*j + p
// in its byte p, exactly the byte order of the packed words, so Ai[gg][j][p] = 2*x[kk]+16 is built
// from contiguous x bytes and one __dp4a covers four weights.
inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    if (n > 0 && k > 0) {
        cudaMemcpyAsync(packed_w, qweight, static_cast<std::size_t>(n) * (k / 8) * sizeof(unsigned int),
                        cudaMemcpyDeviceToDevice, stream);
        cudaMemcpyAsync(packed_s, scales, static_cast<std::size_t>(n) * (k / W4_GROUP) * sizeof(__half),
                        cudaMemcpyDeviceToDevice, stream);
    }
}

// Codes stay unsigned (nib & 7); the passive high bit becomes -8 through the per-group bias, so with
// Ai = 2x + 16 (unsigned, x on the 1/16 grid):  sum 2*x*w = dp4a(Ai, A) - 8*sum Ai  (exact int32).
__global__ __launch_bounds__(THREADS) void w4a16_gemm_kernel(const __half* __restrict__ x,
                                                            const __half2* __restrict__ xin,
                                                            const unsigned int* __restrict__ qweight,
                                                            const __half* __restrict__ scales, __half* __restrict__ y,
                                                            int m, int n, int k) {
    const int lane = threadIdx.x & 127;    // one column
    const int sub = threadIdx.x >> 7;      // two halves of the rows
    const int col = blockIdx.x * COLS + lane;
    const int r0 = blockIdx.y * ROWS + sub * (ROWS / 2);
    __shared__ unsigned int ws[MOS][COLS][4];
    extern __shared__ unsigned short smem[];            // 2x+16 tile, one row per pass

    const int W = k / 8;                   // words per column
    const int G = k / W4_GROUP;            // scale groups per column
    const int nrow = (r0 + ROWS / 2 < m) ? (ROWS / 2) : (m - r0);
    const int step = 16 * MOS;             // words per pass = MOS whole 128-weight groups
    const int dstep = MOS * 32;            // shorts used per row in the tile

    float acc[ROWS / 2][MOS];
#pragma unroll
    for (int r = 0; r < ROWS / 2; ++r)
#pragma unroll
        for (int s = 0; s < MOS; ++s) acc[r][s] = 0.0f;

    int w = 0;
    do {
        const int nq = (w + step <= W) ? MOS : (W - w + 3) >> 2;
        // coalesced 16 B: 16 lanes cover one column's 16 words of a 128-weight group
        if (col < n) {
            for (int q = 0; q < nq; ++q) {
                const int gg = q * 4 + (lane >> 4);
                if (gg < MOS) {
                    const unsigned int* src = qweight + static_cast<std::size_t>(col) * W + w + gg * 4;
                    ws[gg][lane & 15][0] = src[0];
                    ws[gg][lane & 15][1] = src[1];
                    ws[gg][lane & 15][2] = src[2];
                    ws[gg][lane & 15][3] = src[3];
                }
            }
        }
        // x tile for this pass: 16 B (8 shorts) per iteration, one row per pass, whole groups only
        {
            const int per_row = nq * 32;   // shorts per row this pass
            const int seg = per_row >> 3;  // 8-short segments per row
            const int tot = nrow * seg;
            const unsigned int* xs = reinterpret_cast<const unsigned int*>(xin);
            for (int s = threadIdx.x; s < tot; s += THREADS) {
                const int row = s / seg;
                const int off = (s - row * seg) * 4 + w * 4;      // uint index inside the row
                const unsigned int* src = xs + (static_cast<std::size_t>(r0 + row) * (k / 2) + off) / 2;
                unsigned int v0 = src[0], v1 = src[1], v2 = src[2], v3 = src[3];
                unsigned short* dst = smem + row * dstep + (s - row * seg) * 8;
                dst[0] = static_cast<unsigned short>(v0 & 0xffffu);
                dst[1] = static_cast<unsigned short>(v0 >> 16);
                dst[2] = static_cast<unsigned short>(v1 & 0xffffu);
                dst[3] = static_cast<unsigned short>(v1 >> 16);
                dst[4] = static_cast<unsigned short>(v2 & 0xffffu);
                dst[5] = static_cast<unsigned short>(v2 >> 16);
                dst[6] = static_cast<unsigned short>(v3 & 0xffffu);
                dst[7] = static_cast<unsigned short>(v3 >> 16);
            }
        }
        __syncthreads();
        if (col < n) {
            const int gs = w >> 4;             // 128-group index
            const float s0 = __half2float(scales[static_cast<std::size_t>(col) * G + gs]);
            // a 128-group with no scale entry folds to nothing; the last one loses its passive half
            const float sc = (w + 128 > k) ? 0.5f : 1.0f;
            unsigned int lam[MOS][4];
#pragma unroll
            for (int gg = 0; gg < MOS; ++gg)
#pragma unroll
                for (int j = 0; j < 4; ++j) lam[gg][j] = ws[gg][lane][j];
            const int g0 = w >> 5;             // first 32-weight group of the pass
#pragma unroll 1
            for (int q = 0; q < MOS; ++q) {
                if (q >= nq) break;
                const unsigned int negv = ((lam[q][0] >> 7) & 0x01010101u) * 0x7fu;
#pragma unroll
                for (int r = 0; r < ROWS / 2; ++r) {
                    if (r >= nrow) break;
                    const unsigned short* ar = smem + r * dstep + (g0 + q) * 32;
                    const int a0 = static_cast<int>(static_cast<unsigned>(ar[0]) | (static_cast<unsigned>(ar[1]) << 16));
                    const int a1 = static_cast<int>(static_cast<unsigned>(ar[2]) | (static_cast<unsigned>(ar[3]) << 16));
                    const int a2 = static_cast<int>(static_cast<unsigned>(ar[4]) | (static_cast<unsigned>(ar[5]) << 16));
                    const int a3 = static_cast<int>(static_cast<unsigned>(ar[6]) | (static_cast<unsigned>(ar[7]) << 16));
                    int t = 0, u = 0, d;
                    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a0), "r"(lam[q][0]), "r"(0)); t += d;
                    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a0), "r"(negv), "r"(0)); u += d;
                    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a1), "r"(lam[q][1]), "r"(0)); t += d;
                    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a1), "r"(negv), "r"(0)); u += d;
                    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a2), "r"(lam[q][2]), "r"(0)); t += d;
                    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a2), "r"(negv), "r"(0)); u += d;
                    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a3), "r"(lam[q][3]), "r"(0)); t += d;
                    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a3), "r"(negv), "r"(0)); u += d;
                    const int b = __vadd2(__vadd2(a0, a1), __vadd2(a2, a3));
                    const int xs4 = (b & 0xffff) + ((b >> 16) & 0xffff);
                    acc[r][q] += (static_cast<float>(t) - 8.0f * static_cast<float>(xs4)) * s0 * sc;
                }
            }
        }
        __syncthreads();
        w += step;
    } while (w < W);

    for (int r = 0; r < ROWS / 2; ++r) {
        const int row = r0 + r;
        if (col < n && row < m) {
            float sum = 0.0f;
#pragma unroll
            for (int s = 0; s < MOS; ++s) sum += acc[r][s];
            y[static_cast<std::size_t>(row) * n + col] = __float2half_rn(sum);
        }
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + COLS - 1) / COLS, (m + ROWS - 1) / ROWS);
    // one pass of MOS 32-weight groups of x, per row of the block's row half
    const std::size_t tile = static_cast<std::size_t>(ROWS / 2) * (MOS * 32) * sizeof(unsigned short);
    w4a16_gemm_kernel<<<grid, THREADS, tile, stream>>>(x, reinterpret_cast<const __half2*>(x), packed_w, packed_s, y,
                                                       m, n, k);
}
