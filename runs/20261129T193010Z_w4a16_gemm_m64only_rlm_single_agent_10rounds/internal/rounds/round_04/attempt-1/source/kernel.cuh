
// W4A16 GEMM specialised for m=64, k=4096 (group 128), arbitrary n.
// Block = 64 rows x 64 cols, 256 threads (8 warps), 4x4 register tile per
// thread so two blocks fit per SM (16 warps) while each LDS phase (8 lanes)
// touches a single 128B line. Weights repacked to [word][col] in prepare and
// dequantised to floats once per tile in shared memory; x staged as floats and
// prefetched a tile ahead. Operands for k+1 are prefetched while k computes.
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
#define NTHR 256
#define XPAD 68

__device__ __forceinline__ __half2 h2_from_u32(unsigned int u) {
    return __halves2half2(__ushort_as_half((unsigned short)(u & 0xFFFFu)),
                          __ushort_as_half((unsigned short)(u >> 16)));
}

// out[j] = half2(nibble_j(A) - 8, nibble_j(B) - 8), exact in FP16.
__device__ __forceinline__ void dequant_pair(unsigned int A, unsigned int B, __half2* out) {
    const unsigned int C64 = 0x64646464u;
    const unsigned int Xa  = A & 0x0F0F0F0Fu;
    const unsigned int Xb  = B & 0x0F0F0F0Fu;
    const unsigned int Xah = (A >> 4) & 0x0F0F0F0Fu;
    const unsigned int Xbh = (B >> 4) & 0x0F0F0F0Fu;
    const unsigned int Pa0 = __byte_perm(Xa, C64, 0x4240);
    const unsigned int Pb0 = __byte_perm(Xb, C64, 0x4240);
    const unsigned int Pa1 = __byte_perm(Xa, C64, 0x4341);
    const unsigned int Pb1 = __byte_perm(Xb, C64, 0x4341);
    const unsigned int Qa0 = __byte_perm(Xah, C64, 0x4240);
    const unsigned int Qb0 = __byte_perm(Xbh, C64, 0x4240);
    const unsigned int Qa1 = __byte_perm(Xah, C64, 0x4341);
    const unsigned int Qb1 = __byte_perm(Xbh, C64, 0x4341);
    const __half2 M = __floats2half2_rn(1032.f, 1032.f);
    out[0] = __hsub2(h2_from_u32(__byte_perm(Pa0, Pb0, 0x5410)), M);
    out[4] = __hsub2(h2_from_u32(__byte_perm(Pa0, Pb0, 0x7632)), M);
    out[2] = __hsub2(h2_from_u32(__byte_perm(Pa1, Pb1, 0x5410)), M);
    out[6] = __hsub2(h2_from_u32(__byte_perm(Pa1, Pb1, 0x7632)), M);
    out[1] = __hsub2(h2_from_u32(__byte_perm(Qa0, Qb0, 0x5410)), M);
    out[5] = __hsub2(h2_from_u32(__byte_perm(Qa0, Qb0, 0x7632)), M);
    out[3] = __hsub2(h2_from_u32(__byte_perm(Qa1, Qb1, 0x5410)), M);
    out[7] = __hsub2(h2_from_u32(__byte_perm(Qa1, Qb1, 0x7632)), M);
}

__global__ __launch_bounds__(NTHR, 2) void w4a16_gemm_kernel(const __half* __restrict__ x,
                                                             const unsigned int* __restrict__ pw,
                                                             const __half* __restrict__ ps,
                                                             __half* __restrict__ y, int n, int k) {
    __shared__ float xs[KT + 1][XPAD];   // xs[kk][row]
    __shared__ float ws[KT + 1][CBLK];   // ws[kk][col]
    __shared__ float ss[32][CBLK];       // per-group scales

    const int c0  = blockIdx.x * CBLK;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rq  = lane & 3;            // row quad in warp
    const int cg  = lane >> 2;           // column quad
    const int rbase = (warp & 3) * 16 + rq * 4;
    const int cbase = (warp >> 2) * 32 + cg * 4;
    const int ng = k / W4_GROUP;
    const int nw = k / 8;

    for (int i = tid; i < ng * CBLK; i += NTHR) {
        const int g = i / CBLK, c = i - g * CBLK;
        const int gc = c0 + c;
        ss[g][c] = (gc < n) ? __half2float(ps[(size_t)g * n + gc]) : 0.f;
    }

    float facc[4][4], cacc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) { facc[i][j] = 0.f; cacc[i][j] = 0.f; }
    __syncthreads();

    const int xr = tid >> 2, xpart = tid & 3;
    float4 xpref[2];
    {
        const __half* src = x + (size_t)xr * k + xpart * 16;
#pragma unroll
        for (int i = 0; i < 2; ++i) xpref[i] = *((const float4*)(src + 8 * i));
    }

    const int ntile = nw / (KT / 8);
    for (int t = 0; t < ntile; ++t) {
        // stage prefetched x tile t
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const __half2* h = (const __half2*)&xpref[i];
            const int kk = xpart * 16 + i * 8;
            float2 f;
            f = __half22float2(h[0]); xs[kk + 0][xr] = f.x; xs[kk + 1][xr] = f.y;
            f = __half22float2(h[1]); xs[kk + 2][xr] = f.x; xs[kk + 3][xr] = f.y;
            f = __half22float2(h[2]); xs[kk + 4][xr] = f.x; xs[kk + 5][xr] = f.y;
            f = __half22float2(h[3]); xs[kk + 6][xr] = f.x; xs[kk + 7][xr] = f.y;
        }
        // prefetch x tile t+1
        if (t + 1 < ntile) {
            const __half* src = x + (size_t)xr * k + (size_t)(t + 1) * KT + xpart * 16;
#pragma unroll
            for (int i = 0; i < 2; ++i) xpref[i] = *((const float4*)(src + 8 * i));
        }
        // dequantise weights of tile t: 256 threads = 32 col-pairs x 8 word-rows
        {
            const int cp = tid & 31;
            const int wi = tid >> 5;
            const int col = c0 + 2 * cp;
            const size_t off = (size_t)(t * (KT / 8) + wi) * n + col;
            unsigned int A = 0u, B = 0u;
            if (col < n)     A = pw[off];
            if (col + 1 < n) B = pw[off + 1];
            __half2 o[8];
            dequant_pair(A, B, o);
            const int kk0 = wi * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float2 f = __half22float2(o[j]);
                ws[kk0 + j][2 * cp]     = f.x;
                ws[kk0 + j][2 * cp + 1] = f.y;
            }
        }
        __syncthreads();

        float4 xc = *((const float4*)&xs[0][rbase]);
        float4 wc = *((const float4*)&ws[0][cbase]);
#pragma unroll 8
        for (int kk = 0; kk < KT; ++kk) {
            const float4 xn = *((const float4*)&xs[kk + 1][rbase]);
            const float4 wn = *((const float4*)&ws[kk + 1][cbase]);
            const float xf[4] = {xc.x, xc.y, xc.z, xc.w};
            const float wf[4] = {wc.x, wc.y, wc.z, wc.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) cacc[i][j] += xf[i] * wf[j];
            xc = xn; wc = wn;
        }
        // fold one 128-k group into the FP32 accumulators with its scale
        if (t & 1) {
            const int g = t >> 1;
            const float4 sp = *((const float4*)&ss[g][cbase]);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                facc[i][0] += cacc[i][0] * sp.x;
                facc[i][1] += cacc[i][1] * sp.y;
                facc[i][2] += cacc[i][2] * sp.z;
                facc[i][3] += cacc[i][3] * sp.w;
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) cacc[i][j] = 0.f;
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = rbase + i;
        const int colb = c0 + cbase;
        __half* dst = y + (size_t)row * n + colb;
        __half2 o[2];
        o[0] = __floats2half2_rn(facc[i][0], facc[i][1]);
        o[1] = __floats2half2_rn(facc[i][2], facc[i][3]);
        if (colb + 4 <= n) {
            *((float2*)dst) = *((float2*)o);
        } else {
            const __half* oh = (const __half*)o;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (colb + j < n) dst[j] = oh[j];
        }
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + CBLK - 1) / CBLK);
    w4a16_gemm_kernel<<<grid, NTHR, 0, stream>>>(x, packed_w, packed_s, y, n, k);
}
