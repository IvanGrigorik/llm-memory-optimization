// W4A16 GEMM: y[m][n] = x[m][k] (FP16) x int4 weights, one FP16 scale per 128 weights.
// Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k

// prepare: every 128-weight group of a column owns 16 consecutive uint4 slots; slot s
// holds the group words {s, s+4, s+8, s+12}.  Slot word j feeds nibble (j-1)&3 of the even
// codes and nibble j&3 of the odd codes, so one 16 B slot yields 8 codes for __dp4a.
//   packed_w[(c*G + g*16 + s)*4 + j] = qweight[c][g*16 + s + 4*j],  G = k/128
// Scales are transposed to packed_s[g*n + c] (column-major, n-multiple padded).
inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int G = k / W4_GROUP;
    const int W = k / 8;
    unsigned int* d_tmp = nullptr;
    __half* s_tmp = nullptr;
    int rows = 1024;
    while (rows > 1 && (long long)rows * W * 4 * 4 > (64LL << 20)) rows >>= 1;  // keep staging in L2
    cudaMallocAsync(&d_tmp, (std::size_t)rows * W * 4 * sizeof(unsigned int), stream);
    cudaMallocAsync(&s_tmp, (std::size_t)G * n * sizeof(__half), stream);
    for (int c0 = 0; c0 < n; c0 += rows) {
        const int r = (c0 + rows <= n) ? rows : n - c0;
        for (int c = c0; c < c0 + r; ++c) {
            const unsigned int* w = qweight + (std::size_t)c * W;
            unsigned int* o = d_tmp + (std::size_t)(c - c0) * W * 4;
            for (int g = 0; g < G; ++g)
                for (int s = 0; s < 16; ++s)
                    for (int j = 0; j < 4; ++j) o[(g * 16 + s) * 4 + j] = w[g * 16 + s + 4 * j];
            const __half* sg = scales + (std::size_t)c * G;
            for (int g = 0; g < G; ++g) s_tmp[(std::size_t)g * n + c] = sg[g];
        }
        cudaMemcpy2DAsync(packed_w + (std::size_t)c0 * W * 4, (std::size_t)n * W * 4 * sizeof(unsigned int), d_tmp,
                          (std::size_t)r * W * 4 * sizeof(unsigned int), (std::size_t)r * W * 4 * sizeof(unsigned int),
                          (std::size_t)G, cudaMemcpyDeviceToDevice, stream);
    }
    cudaMemcpyAsync(packed_s, s_tmp, (std::size_t)G * n * sizeof(__half), cudaMemcpyDeviceToDevice, stream);
    cudaFreeAsync(s_tmp, stream);
    cudaFreeAsync(d_tmp, stream);
}

// 8 4-bit codes in the even/odd interleaved byte order of the x words: low 2 bytes from slot
// words 2,3 (even codes of 2*step and 2*step+1), high 2 bytes from words 0,1 (odd codes).
__device__ __forceinline__ unsigned int w4_codes(const uint4 v) {
    const unsigned int m0 = (v.x >> 4) & 0x0f0f0f0fu;
    const unsigned int m1 = (v.y >> 4) & 0x0f0f0f0fu;
    const unsigned int m2 = (v.z >> 4) & 0x0f0f0f0fu;
    const unsigned int m3 = (v.w >> 4) & 0x0f0f0f0fu;
    return __byte_perm(m0, m1, 0x6420u) | (__byte_perm(m2, m3, 0x6420u) << 8);
}

__device__ __forceinline__ unsigned int w4_dp4a(const unsigned int a, const unsigned int b, const unsigned int c) {
    return __dp4a(a, b, c);
}

__device__ __forceinline__ int w4_log2(int v) { return v == 8 ? 3 : (v == 4 ? 2 : 0); }

// RPT rows per block (2 or 4), P steps (8 weights of each of 256 columns) in flight.
template <int RPT, int P>
__global__ __launch_bounds__(256) void w4a16_gemm_kernel(const __half* __restrict__ x,
                                                        const unsigned int* __restrict__ qweight,
                                                        const __half* __restrict__ scales, __half* __restrict__ y,
                                                        int n, int k, int m) {
    constexpr int NW = (RPT == 2) ? 8 : 4;  // column groups of 8 x 32 columns
    constexpr int NZ = 8192;                // bytes of code words per column group
    constexpr int NP = RPT * 32;            // code rows of this block
    constexpr int RX = RPT * 4;             // weight-load ticks = RX*32 slot loads
    __shared__ __align__(16) unsigned int ci[RPT][16][32];  // [row][4 word slots][8 columns]
    __shared__ __align__(16) uint4 wt[P][256];
    __shared__ __align__(16) unsigned int xg[NW * NZ / 4];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c0 = blockIdx.x * 256;
    const int rowc = blockIdx.y * RPT;
    const int nstep = k >> 3;
    const int rx = lane >> 3;                     // 4 column groups of 64 B per warp

    // --- x pixels xq = 8x + 8 (uint8, exact), one 16 B chunk per (row, slot, tid&3)
    {
        const int tq = (tid >> 2) & 7;
        const int xcol = (tid & 3) << 5;
#pragma unroll
        for (int rr = 0; rr < RPT; ++rr) {
            const int r = rowc + rr;
            unsigned int v = 0u;
            if (r < m && 16 * tq >= 8 && 16 * tq < k)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __half2 h =
                        *reinterpret_cast<const __half2*>(x + (std::size_t)r * k + xcol + tq * 16 + 2 * j);
                    const unsigned int a = (unsigned int)__half2int_rn(__low2half(h));
                    const unsigned int b = (unsigned int)__half2int_rn(__high2half(h));
                    v |= ((8 * a + 8) & 0xffu) << (8 * j);
                    v |= ((8 * b + 8) & 0xffu) << (8 * j + 16);
                }
            ci[rr][tq][tid & 3] = v;
        }
    }
    __syncthreads();
    // --- x code words: thread (tid&7) holds every 8th codeword; 27 B per (row, column group)
    for (int pass = 0; pass < NP / 8; ++pass) {
        const int r = warp + 8 * pass;
        const int xq = (tid >> 2) & 3;
        const int b = (tid & 3) << 2;
        const int xp = 32 * xq - 8;
        const unsigned int* cp = ci[r / RPT][(r % RPT) * 4 + xq];
        unsigned int e = 0u, o = 0u;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = xp + b + j;
            const unsigned int v = (idx >= 0) ? cp[idx & 7] : 0u;
            e |= (unsigned int)__byte_perm(v, v, 0x5140u) << (8 * j);
            o |= (unsigned int)__byte_perm(v, v, 0x7362u) << (8 * j);
        }
        const int cgrp = (r >> 2) & ((1 << w4_log2(NW)) - 1);  // 4 rows per column group
        const int r4 = r & 3;
        xg[cgrp * (NZ / 4) + r * 27 + (tid & 7) + 6 * r4 + (r >> 6) * 3] = e | (o << 8);
    }
    __syncthreads();

    float acc[RPT][8];
#pragma unroll
    for (int rr = 0; rr < RPT; ++rr)
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[rr][i] = 0.0f;

    // per-thread x code words: 4 rows (r0..r0+3RPT) of this step, (tid&7) fixes the column slot
    const int colgrp = (tid >> 2) & ((1 << w4_log2(NW)) - 1);
    const int r0 = warp % RPT;
    const unsigned int* xb = xg + colgrp * (NZ / 4) + r0 * 27 + (tid & 7) + (r0 >> 2) * 3;
    const int4* gw = reinterpret_cast<const int4*>(qweight) + (std::size_t)c0 * (k / 2) / 4;
    const __half* sp = scales + (std::size_t)((warp - r0) / RPT) * n + (c0 + (tid >> 2));
    const int nloops = (nstep + P - 1) / P;
    const bool act = (RPT < 4) || (colgrp == 0);

    const int slot = rx * 64 + (p << 2) + (tq & 3);   // 16 B slot of every k-group this thread loads
    int pb = 0, pf = 0;
    {
        const unsigned int* cw = reinterpret_cast<const unsigned int*>(ci[0]) + (tid >> 2);
#pragma unroll
        for (int t = 0; t < RX; ++t) {
            const int st = (t < P - 1) ? P : t + 1;
            if (st < P) {
                const int4* a = gw + ((std::size_t)slot * k / 32 + (std::size_t)st * 4 + (t & 7)) * 4;
                wt[pb][slot] = __ldg(reinterpret_cast<const uint4*>(a));
            }
            if (st < nloops) {
                const int4* a = gw + ((std::size_t)slot * k / 32 + (std::size_t)st * 4 + (t & 7)) * 4;
                wt[pf][slot] = __ldg(reinterpret_cast<const uint4*>(a));
            }
        }
    }
    __syncthreads();

    for (int s = 0; s < nloops; ++s) {
        const int s1 = s + P;  // next tile in flight; tiles being read were loaded P steps ago
        if (s1 < nloops) {
#pragma unroll
            for (int t = 0; t < RX; ++t) {
                const int4* a = gw + ((std::size_t)slot * k / 32 + (std::size_t)s1 * 4 + (t & 7)) * 4;
                wt[pb][slot] = __ldg(reinterpret_cast<const uint4*>(a));
            }
        }
        const unsigned int* xt = xb + ((nstep + 1 - s * 8) << 2);
        const float f = __half2float(sp[4 * s]);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int4 wv = reinterpret_cast<const int4*>(wt[pb])[i * 32 + rx * 8 + (tid >> 2)];
            const unsigned int c = w4_codes(*reinterpret_cast<const uint4*>(&wv));
            const unsigned int b8 = w4_dp4a(0x08080808u, c, 0u);
            const int4 xv = *reinterpret_cast<const int4*>(xt - i * 3);
            acc[0][i] += f * (__int2float_rn(w4_dp4a((unsigned int)xv.x, c, 0u)) - __int2float_rn((int)b8));
            if (RPT > 1 && act) {
                acc[1][i] += f * (__int2float_rn(w4_dp4a((unsigned int)xv.y, c, 0u)) - __int2float_rn((int)b8));
                if (RPT > 2 && colgrp == 0) {
                    acc[2][i] += f * (__int2float_rn(w4_dp4a((unsigned int)xv.z, c, 0u)) - __int2float_rn((int)b8));
                    acc[3][i] += f * (__int2float_rn(w4_dp4a((unsigned int)xv.w, c, 0u)) - __int2float_rn((int)b8));
                }
            }
        }
        pb = (pb + 1) & (P - 1);
        if ((s & 7) == 7 && s + 1 < nloops) __syncthreads();
    }

    // epilogue: one FP16 rounding per output
    const int cl = c0 + rx * 64 + (tid >> 2);
    const int rowb = rowc + r0;
#pragma unroll
    for (int rr = 0; rr < RPT; ++rr) {
        if (RPT == 4 && colgrp != 0 && rr >= 2) continue;
        const int r = rowb + rr * RPT;
        if (r < m) y[(std::size_t)r * n + cl] = __float2half_rn(acc[rr][0]);
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const int nb = n / 256;
    if (m <= 4)
        w4a16_gemm_kernel<2, 4><<<dim3(nb, (m + 1) / 2), 256, 0, stream>>>(x, packed_w, packed_s, y, n, k, m);
    else
        w4a16_gemm_kernel<4, 4><<<dim3(nb, (m + 3) / 4), 256, 0, stream>>>(x, packed_w, packed_s, y, n, k, m);
}
