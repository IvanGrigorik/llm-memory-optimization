
// W4A16 GEMM specialised for m=64, k=4096 (group 128), arbitrary n.
// Block = 64 rows x 64 cols, 128 threads, 4x8 register tile per thread.
// Weights are repacked to [word][col] in prepare so column reads coalesce.
// Per 64-wide k tile the block dequantises nibbles to column-pair half2 in
// shared memory; x tile is staged pre-broadcast as half2. Inner loop is
// 16 __hfma2 per k from two 128-bit shared loads; FP16 chunk accumulation
// (one 128-k group) is flushed into FP32 accumulators with the group scale.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;

__global__ void w4a16_repack_kernel(const unsigned int* __restrict__ qweight,
                                    const __half* __restrict__ scales,
                                    unsigned int* __restrict__ packed_w,
                                    __half* __restrict__ packed_s,
                                    int n, int nw, int ng) {
    const int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nw * n; i += stride) {
        const int word = i / n;
        const int col = i - word * n;
        packed_w[i] = qweight[(size_t)col * nw + word];
    }
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < ng * n; i += stride) {
        const int g = i / n;
        const int col = i - g * n;
        packed_s[i] = scales[(size_t)col * ng + g];
    }
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int nw = k / 8, ng = k / W4_GROUP;
    const long long tot = (long long)nw * n;
    const int threads = 256;
    int blocks = (int)((tot + threads - 1) / threads);
    if (blocks > 4096) blocks = 4096;
    if (blocks < 1) blocks = 1;
    w4a16_repack_kernel<<<blocks, threads, 0, stream>>>(qweight, scales, packed_w, packed_s, n, nw, ng);
}

#define CBLK 64
#define KT   64
#define NTHR 128
#define RPAD 68

__device__ __forceinline__ __half2 h2_from_u32(unsigned int u) {
    return __halves2half2(__ushort_as_half((unsigned short)(u & 0xFFFFu)),
                          __ushort_as_half((unsigned short)(u >> 16)));
}

// A = packed word of column c, B = packed word of column c+1.
// out[j] = half2(w[c][kk0+j], w[c+1][kk0+j]); nibbles are (value - 8) already.
__device__ __forceinline__ void dequant_pair(unsigned int A, unsigned int B, __half2* out) {
    const unsigned int C64 = 0x64646464u;
    const unsigned int Xa  = A & 0x0F0F0F0Fu;
    const unsigned int Xb  = B & 0x0F0F0F0Fu;
    const unsigned int Xah = (A >> 4) & 0x0F0F0F0Fu;
    const unsigned int Xbh = (B >> 4) & 0x0F0F0F0Fu;
    const unsigned int Pa0 = __byte_perm(Xa, C64, 0x4240);  // half2(1024+a0, 1024+a4)
    const unsigned int Pb0 = __byte_perm(Xb, C64, 0x4240);
    const unsigned int Pa1 = __byte_perm(Xa, C64, 0x4341);  // a2 / a6
    const unsigned int Pb1 = __byte_perm(Xb, C64, 0x4341);
    const unsigned int Qa0 = __byte_perm(Xah, C64, 0x4240); // a1 / a5
    const unsigned int Qb0 = __byte_perm(Xbh, C64, 0x4240);
    const unsigned int Qa1 = __byte_perm(Xah, C64, 0x4341); // a3 / a7
    const unsigned int Qb1 = __byte_perm(Xbh, C64, 0x4341);
    const __half2 M = __floats2half2_rn(1032.f, 1032.f);    // 1024 bias + 8 offset
    out[0] = __hsub2(h2_from_u32(__byte_perm(Pa0, Pb0, 0x5410)), M);
    out[4] = __hsub2(h2_from_u32(__byte_perm(Pa0, Pb0, 0x7632)), M);
    out[2] = __hsub2(h2_from_u32(__byte_perm(Pa1, Pb1, 0x5410)), M);
    out[6] = __hsub2(h2_from_u32(__byte_perm(Pa1, Pb1, 0x7632)), M);
    out[1] = __hsub2(h2_from_u32(__byte_perm(Qa0, Qb0, 0x5410)), M);
    out[5] = __hsub2(h2_from_u32(__byte_perm(Qa0, Qb0, 0x7632)), M);
    out[3] = __hsub2(h2_from_u32(__byte_perm(Qa1, Qb1, 0x5410)), M);
    out[7] = __hsub2(h2_from_u32(__byte_perm(Qa1, Qb1, 0x7632)), M);
}

__global__ __launch_bounds__(NTHR) void w4a16_gemm_kernel(const __half* __restrict__ x,
                                                          const unsigned int* __restrict__ pw,
                                                          const __half* __restrict__ ps,
                                                          __half* __restrict__ y, int n, int k) {
    __shared__ __half2 xs[KT][RPAD];     // xs[kk][row] = (x,x)
    __shared__ __half2 ws[KT][CBLK / 2]; // ws[kk][colpair]
    __shared__ __align__(16) __half ss[32][CBLK];

    const int c0  = blockIdx.x * CBLK;
    const int tid = threadIdx.x;
    const int rg  = tid >> 3;   // rows rg*4 .. rg*4+3
    const int cg  = tid & 7;    // cols cg*8 .. cg*8+7

    const int ng = k / W4_GROUP;
    const int nw = k / 8;

    for (int i = tid; i < ng * CBLK; i += NTHR) {
        const int g = i / CBLK, c = i - g * CBLK;
        const int gc = c0 + c;
        ss[g][c] = (gc < n) ? ps[(size_t)g * n + gc] : __ushort_as_half((unsigned short)0);
    }

    float facc[4][8];
    __half2 hacc[4][4];
    const __half2 zero2 = __floats2half2_rn(0.f, 0.f);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) facc[i][j] = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) hacc[i][j] = zero2;
    }
    __syncthreads();

    const int ntile = nw / (KT / 8);
    for (int t = 0; t < ntile; ++t) {
        // ---- x tile: thread (r, part) loads 32 halves = half of a 64-wide row
        {
            const int r    = tid >> 1;
            const int part = tid & 1;
            const __half* src = x + (size_t)r * k + t * KT + part * 32;
            float4 v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = *((const float4*)(src + 8 * i));
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const __half2* h = (const __half2*)&v[i];
                const int kk = part * 32 + i * 8;
                xs[kk + 0][r] = __half2half2(__low2half(h[0]));
                xs[kk + 1][r] = __half2half2(__high2half(h[0]));
                xs[kk + 2][r] = __half2half2(__low2half(h[1]));
                xs[kk + 3][r] = __half2half2(__high2half(h[1]));
                xs[kk + 4][r] = __half2half2(__low2half(h[2]));
                xs[kk + 5][r] = __half2half2(__high2half(h[2]));
                xs[kk + 6][r] = __half2half2(__low2half(h[3]));
                xs[kk + 7][r] = __half2half2(__high2half(h[3]));
            }
        }
        // ---- weights: dequantise 64 columns of the tile
        {
            const int cp = tid & 31;
            const int col = c0 + 2 * cp;
            const int wbase = tid >> 5;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int wi = wbase + 4 * q;
                const size_t off = (size_t)(t * (KT / 8) + wi) * n + col;
                unsigned int A = 0u, B = 0u;
                if (col < n)     A = pw[off];
                if (col + 1 < n) B = pw[off + 1];
                __half2 out[8];
                dequant_pair(A, B, out);
                const int kk0 = wi * 8;
#pragma unroll
                for (int j = 0; j < 8; ++j) ws[kk0 + j][cp] = out[j];
            }
        }
        __syncthreads();

        // ---- compute
        const int rbase = rg * 4;
        const int cbase = cg * 4;
#pragma unroll 4
        for (int kk = 0; kk < KT; ++kk) {
            __half2 xq[4], wq[4];
            *((float4*)xq) = *((const float4*)&xs[kk][rbase]);
            *((float4*)wq) = *((const float4*)&ws[kk][cbase]);
            hacc[0][0] = __hfma2(xq[0], wq[0], hacc[0][0]);
            hacc[0][1] = __hfma2(xq[0], wq[1], hacc[0][1]);
            hacc[0][2] = __hfma2(xq[0], wq[2], hacc[0][2]);
            hacc[0][3] = __hfma2(xq[0], wq[3], hacc[0][3]);
            hacc[1][0] = __hfma2(xq[1], wq[0], hacc[1][0]);
            hacc[1][1] = __hfma2(xq[1], wq[1], hacc[1][1]);
            hacc[1][2] = __hfma2(xq[1], wq[2], hacc[1][2]);
            hacc[1][3] = __hfma2(xq[1], wq[3], hacc[1][3]);
            hacc[2][0] = __hfma2(xq[2], wq[0], hacc[2][0]);
            hacc[2][1] = __hfma2(xq[2], wq[1], hacc[2][1]);
            hacc[2][2] = __hfma2(xq[2], wq[2], hacc[2][2]);
            hacc[2][3] = __hfma2(xq[2], wq[3], hacc[2][3]);
            hacc[3][0] = __hfma2(xq[3], wq[0], hacc[3][0]);
            hacc[3][1] = __hfma2(xq[3], wq[1], hacc[3][1]);
            hacc[3][2] = __hfma2(xq[3], wq[2], hacc[3][2]);
            hacc[3][3] = __hfma2(xq[3], wq[3], hacc[3][3]);
        }
        // ---- flush one 128-k group into FP32 with its scale
        if (t & 1) {
            const int g = t >> 1;
            const __half2* sp = (const __half2*)&ss[g][cg * 8];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __half22float2(hacc[i][j]);
                    const float2 s = __half22float2(sp[j]);
                    facc[i][2 * j]     += f.x * s.x;
                    facc[i][2 * j + 1] += f.y * s.y;
                    hacc[i][j] = zero2;
                }
            }
        }
        __syncthreads();
    }

    // ---- store
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = rg * 4 + i;
        const int colb = c0 + cg * 8;
        __half* dst = y + (size_t)row * n + colb;
        __half2 o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = __floats2half2_rn(facc[i][2 * j], facc[i][2 * j + 1]);
        if (colb + 8 <= n) {
            *((float4*)dst) = *((float4*)o);
        } else {
            const __half* oh = (const __half*)o;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                if (colb + j < n) dst[j] = oh[j];
        }
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + CBLK - 1) / CBLK);
    w4a16_gemm_kernel<<<grid, NTHR, 0, stream>>>(x, packed_w, packed_s, y, n, k);
}
