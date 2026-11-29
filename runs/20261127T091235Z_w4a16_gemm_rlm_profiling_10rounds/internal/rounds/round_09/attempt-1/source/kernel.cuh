
// W4A16 GEMM: y[m][n] = x[m][k] * W[n][k], W = (nib - 8) * scale per 128-group.
// Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;   // weights per scale along k
constexpr int COLS = 256;       // columns per block (threadIdx.x % 128 -> column lane, warp pairs)
constexpr int ROWS = 8;         // rows per block
constexpr int THREADS = 256;
constexpr int MOS = 4;          // steps (4 words = 32 weights) staged per pass

// Word layout per 128-weight group (16 words): gg = word/4, j = word%4 holds kk = 32*gg + 4*j + p
// in its byte p. That is exactly the byte order of the packed words, so Ai[gg][j][p] = 2*x[kk]+16
// is built from contiguous x bytes and one __dp4a covers four weights.
inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    if (n > 0 && k > 0) {
        cudaMemcpyAsync(packed_w, qweight, static_cast<std::size_t>(n) * (k / 8) * sizeof(unsigned int),
                        cudaMemcpyDeviceToDevice, stream);
    }
    if (n > 0 && k > 0) {
        cudaMemcpyAsync(packed_s, scales, static_cast<std::size_t>(n) * (k / W4_GROUP) * sizeof(__half),
                        cudaMemcpyDeviceToDevice, stream);
    }
}

// Codes stay unsigned (nib & 7); the passive high bit becomes -8 via the group bias, so with
// Ai = 2x + 16 (unsigned, x on the 1/16 grid):  sum 2*x*w = dp4a(Ai, A) - 8*sum Ai.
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
    __shared__ unsigned short ax[ROWS / 2][MOS * 4][128];

    const int W = k / 8;                   // words per column
    const int G = k / W4_GROUP;            // scale groups per column
    const int stop = (r0 + ROWS / 2 < m) ? (r0 + ROWS / 2) : m;

    float acc[ROWS / 2][MOS];
    float xsum[ROWS / 2][MOS];
#pragma unroll
    for (int r = 0; r < ROWS / 2; ++r) {
#pragma unroll
        for (int s = 0; s < MOS; ++s) {
            acc[r][s] = 0.0f;
            xsum[r][s] = 0.0f;
        }
    }

    const int step = 16 * MOS;             // words per pass = MOS whole 128-weight groups
    int w = 0;
    do {
        // coalesced, 16 B: 16 lanes cover one column's 16 words of a group
        if (col < n) {
            const int nq = (w + step <= W) ? MOS : (W - w + 3) >> 2;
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
        // x tile for this pass, 128-bit copies of the 2x+16 words
        {
            const int per_row = step * 4;  // unsigned shorts per row (one group of code)
            const int tot = (ROWS / 2) * MOS * 128;
            const int nseg = (w + step <= W) ? (tot >> 3) : (((stop - r0) * per_row + 7) >> 3);
            const unsigned int* xs = reinterpret_cast<const unsigned int*>(xin);
            for (int s = threadIdx.x; s < nseg; s += THREADS) {
                const int row = s / (per_row / 8);
                const int off = (s % (per_row / 8)) * 4 + w * 4;   // in uint units (2 ushorts each)
                unsigned int v[4];
                if (row < stop - r0) {
                    const unsigned int* src =
                        xs + (static_cast<std::size_t>(r0 + row) * (k / 2) + off) / 2;
#pragma unroll
                    for (int u = 0; u < 4; ++u) v[u] = src[u];
                } else {
#pragma unroll
                    for (int u = 0; u < 4; ++u) v[u] = 0u;
                }
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    unsigned short* dst = &ax[row][0][0] + (s % (per_row / 8)) * 8 + u * 2;
                    dst[0] = static_cast<unsigned short>(v[u] & 0xffffu);
                    dst[1] = static_cast<unsigned short>(v[u] >> 16);
                }
            }
        }
        __syncthreads();
        if (col < n) {
            const int gq = w >> 2;             // word group index
            const int gs = w >> 4;             // 128-group index
            const float s0 = __half2float(scales[static_cast<std::size_t>(col) * G + gs]);
            unsigned int lam[MOS][4];
#pragma unroll
            for (int gg = 0; gg < MOS; ++gg) {
#pragma unroll
                for (int j = 0; j < 4; ++j) lam[gg][j] = ws[gg][lane][j];
            }
            const int nq = (w + step <= W) ? MOS : (W - w + 3) >> 2;
#pragma unroll 1
            for (int q = 0; q < MOS; ++q) {
                if (q >= nq) break;
                // four dp4a per row: two for the real codes, two for the sign bias
                const unsigned int neg = lam[q][0] & 0x80808080u;
                const unsigned int pos = lam[q][0] & 0x7f7f7f7fu;
                const unsigned int negv = (neg >> 7) * 0x7fu;
#pragma unroll
                for (int r = 0; r < ROWS / 2; ++r) {
                    const unsigned short* ar = ax[r][q * 4];
                    int t = 0;
                    int u = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int a = ar[2 * j] | (ar[2 * j + 1] << 16);
                        int d;
                        asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(lam[q][j]), "r"(0));
                        t += d;
                        int e;
                        asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(e) : "r"(a), "r"(negv), "r"(0));
                        u += e;
                    }
                    const int b = __vadd2(static_cast<int>(ar[0] | (ar[1] << 16)),
                                          static_cast<int>(ar[2] | (ar[3] << 16)));
                    const int c = __vadd2(b, static_cast<int>(ar[4] | (ar[5] << 16)));
                    const int e = __vadd2(c, static_cast<int>(ar[6] | (ar[7] << 16)));
                    const int xs4 = (e & 0xffff) + (e >> 16);
                    const float term = (static_cast<float>(t) - 8.0f * static_cast<float>(xs4)) * s0;
                    if (w + q * 4 <= W - 4) {
                        acc[r][q] += term;
                    } else {
                        acc[r][q] += term * 0.5f;
                        acc[r][q] += term * 0.5f;
                    }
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
    w4a16_gemm_kernel<<<grid, THREADS, 0, stream>>>(x, reinterpret_cast<const __half2*>(x),
                                                    packed_w, packed_s, y, m, n, k);
}
