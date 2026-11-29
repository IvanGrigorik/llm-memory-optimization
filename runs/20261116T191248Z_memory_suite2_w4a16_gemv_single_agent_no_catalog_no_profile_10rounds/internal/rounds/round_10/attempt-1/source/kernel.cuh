// W4A16 GEMV: block-cooperative k-split (4KB contiguous reads), streaming cache hints.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k

constexpr int W4_BLOCK  = 256;                 // 8 warps per block
constexpr int W4_WARPS  = W4_BLOCK / 32;       // 8
constexpr int W4_COLS   = 8;                   // columns per block column-group
constexpr int W4_ROWS   = 4;                   // x rows accumulated per weight pass
constexpr int W4_GROUPS = 4;                   // column groups per block (32 columns)
constexpr int W4_CHUNK  = 128;                 // words handled per warp per iteration
constexpr int W4_STRIDE = W4_CHUNK * W4_WARPS; // words per block iteration (1024 = 4KB)

// __uint_as_float(0x4B000000 | (v & mask)) == 2^23 + n * 2^bit  (n = 4-bit nibble),
// so (*inv) - c is exactly (float)(n - 8) for inv = 2^-bit, c = 2^23*2^-bit + 8.
#define W4_NIB(v, mask, inv, c) fmaf(__uint_as_float(0x4B000000u | ((v) & (mask))), (inv), -(c))

__global__ void __launch_bounds__(W4_BLOCK) w4a16_gemv_kernel(
        const __half* __restrict__ x, const unsigned int* __restrict__ qweight,
        const __half* __restrict__ scales, float* __restrict__ y,
        int m, int n, int k) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwords = k >> 3;         // uint32 words per weight row (multiple of 16)
    const int ngroup = k / W4_GROUP;   // scales per weight row
    __shared__ float red[W4_GROUPS][W4_WARPS][W4_ROWS * W4_COLS];

    for (int row0 = 0; row0 < m; row0 += W4_ROWS) {
        const __half* xr[W4_ROWS];
#pragma unroll
        for (int r = 0; r < W4_ROWS; ++r) {
            int rr = row0 + r; if (rr >= m) rr = m - 1;
            xr[r] = x + (long long)rr * k;
        }

        for (int gi = 0; gi < W4_GROUPS; ++gi) {
            const int col0 = (blockIdx.x * W4_GROUPS + gi) * W4_COLS;
            const unsigned int* wq[W4_COLS];
            const __half* sc[W4_COLS];
            float acc[W4_ROWS][W4_COLS];
#pragma unroll
            for (int c = 0; c < W4_COLS; ++c) {
                int col = col0 + c; if (col >= n) col = n - 1;
                wq[c] = qweight + (long long)col * nwords;
                sc[c] = scales + (long long)col * ngroup;
#pragma unroll
                for (int r = 0; r < W4_ROWS; ++r) acc[r][c] = 0.0f;
            }

            // The 8 warps split k, so the block covers W4_STRIDE consecutive words
            // (4KB per column) per iteration -> long contiguous DRAM bursts.
            for (int base = 0; base < nwords; base += W4_STRIDE) {
                const int w = base + W4_CHUNK * warp + 4 * lane;
                const bool contrib = (w <= nwords - 4);
                const int wo = contrib ? w : (nwords - 4);  // clamped, loads stay in bounds
                const int g = wo >> 4;                      // 128-weight scale group

                uint4 pw[W4_COLS];
                float sf[W4_COLS];
#pragma unroll
                for (int c = 0; c < W4_COLS; ++c) {
                    pw[c] = __ldcs(reinterpret_cast<const uint4*>(wq[c] + wo));
                    sf[c] = contrib ? __half2float(__ldcs(sc[c] + g)) : 0.0f;
                }

#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int ws = wo + sub;
                    float xf[W4_ROWS][8];
#pragma unroll
                    for (int r = 0; r < W4_ROWS; ++r) {
                        uint4 xv = *reinterpret_cast<const uint4*>(xr[r] + 8 * ws);
                        xf[r][0] = __half2float(__ushort_as_half((unsigned short)(xv.x & 0xFFFFu)));
                        xf[r][1] = __half2float(__ushort_as_half((unsigned short)(xv.x >> 16)));
                        xf[r][2] = __half2float(__ushort_as_half((unsigned short)(xv.y & 0xFFFFu)));
                        xf[r][3] = __half2float(__ushort_as_half((unsigned short)(xv.y >> 16)));
                        xf[r][4] = __half2float(__ushort_as_half((unsigned short)(xv.z & 0xFFFFu)));
                        xf[r][5] = __half2float(__ushort_as_half((unsigned short)(xv.z >> 16)));
                        xf[r][6] = __half2float(__ushort_as_half((unsigned short)(xv.w & 0xFFFFu)));
                        xf[r][7] = __half2float(__ushort_as_half((unsigned short)(xv.w >> 16)));
                    }
#pragma unroll
                    for (int c = 0; c < W4_COLS; ++c) {
                        const unsigned int p = (sub == 0) ? pw[c].x : (sub == 1) ? pw[c].y
                                              : (sub == 2) ? pw[c].z : pw[c].w;
                        const unsigned int q = p >> 16;  // nibbles 4..7 -> safe mantissa bits
                        const float s = sf[c];
                        const float w0 = W4_NIB(p, 0x0000000Fu, 1.0f,             8388616.0f) * s;
                        const float w1 = W4_NIB(p, 0x000000F0u, 0.0625f,          524296.0f)  * s;
                        const float w2 = W4_NIB(p, 0x00000F00u, 0.00390625f,      32776.0f)   * s;
                        const float w3 = W4_NIB(p, 0x0000F000u, 0.000244140625f,  2056.0f)    * s;
                        const float w4 = W4_NIB(q, 0x0000000Fu, 1.0f,             8388616.0f) * s;
                        const float w5 = W4_NIB(q, 0x000000F0u, 0.0625f,          524296.0f)  * s;
                        const float w6 = W4_NIB(q, 0x00000F00u, 0.00390625f,      32776.0f)   * s;
                        const float w7 = W4_NIB(q, 0x0000F000u, 0.000244140625f,  2056.0f)    * s;
#pragma unroll
                        for (int r = 0; r < W4_ROWS; ++r) {
                            float a = acc[r][c];
                            a = fmaf(xf[r][0], w0, a);
                            a = fmaf(xf[r][1], w1, a);
                            a = fmaf(xf[r][2], w2, a);
                            a = fmaf(xf[r][3], w3, a);
                            a = fmaf(xf[r][4], w4, a);
                            a = fmaf(xf[r][5], w5, a);
                            a = fmaf(xf[r][6], w6, a);
                            a = fmaf(xf[r][7], w7, a);
                            acc[r][c] = a;
                        }
                    }
                }
            }

            // warp-reduce the lane split, then combine the 8 warps through smem
#pragma unroll
            for (int i = 0; i < W4_ROWS * W4_COLS; ++i) {
                float v = acc[i >> 3][i & 7];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
                if (lane == 0) red[gi][warp][i] = v;
            }
            __syncthreads();
            if (warp == 0) {
                const int rr = row0 + (lane >> 3);
                const int col = col0 + (lane & 7);
                float v = red[gi][0][lane];
#pragma unroll
                for (int w2 = 1; w2 < W4_WARPS; ++w2) v += red[gi][w2][lane];
                if (rr < m && col < n) __stcs(y + (long long)rr * n + col, v);
            }
        }
        __syncthreads();  // reuse of red[] in the next row pass
    }
}

inline void launch_w4a16_gemv(const __half* x, const unsigned int* qweight, const __half* scales, float* y, int m,
                              int n, int k, cudaStream_t stream) {
    const int cols_per_block = W4_COLS * W4_GROUPS;
    const dim3 grid((n + cols_per_block - 1) / cols_per_block);
    w4a16_gemv_kernel<<<grid, W4_BLOCK, 0, stream>>>(x, qweight, scales, y, m, n, k);
}
