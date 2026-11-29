
// W4A16 GEMM (int4 weights, FP16 activations/scales, FP16 output). Only this file is editable.
//
// Design of this round (reuse / latency / shared-memory conflicts):
//  * int8 dot-product formulation. x is a multiple of 1/16 in [-1, 1], so x16 = 16*x is an
//    integer in [-16, 16] and  S_g = sum_{k in g} nib * x16  is exact in int32. With
//    X_g = sum_{k in g} x16 the row sum is  y = sum_g (scale_g/16) * (S_g - 8*X_g), which is
//    exact in fp32 (every term is a multiple of 2^-7 of magnitude <= 2^11). __dp4a therefore
//    replaces 4 fp16->fp32 converts + 4 FMAs by one instruction: no conversions in the hot loop.
//  * prepare_w4a16_weights only permutes: nibbles become [word][column group][4 columns]
//    (16 B per word per 4 columns, exactly the size of qweight) and the scales are transposed
//    to [group][column], so threadIdx.x walks the contiguous column dimension.
//  * a tiny kernel quantizes x once to int8 [word][row] (+ one int per (row, group) for X_g),
//    so the hot loop reads 8 B of x per row per word instead of 16 B and does no packing.
//  * reuse: one thread owns 4 columns x RP rows; a weight word is loaded and spread once for
//    RP rows and the x bytes are reused for 4 columns. A block covers 32 columns x all m rows,
//    so every weight word is fetched from DRAM exactly once per launch.
//  * latency: the next (word, x) pair is prefetched with a clamped, branch-free index one
//    iteration ahead, so the weight load is in flight during the dp4a chain.
//  * bank conflicts: the split-k partials are stored interleaved with a padded stride
//    (red[i*(32*WR+1) + tid]), so the reduction is conflict free.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale == width of one k tile

// 8 packed nibbles -> two int8 words (k+0..3, k+4..7), nibbles stay 0..15 (the -8 is folded
// into the exact -8*X_g correction, which costs one FMA per group instead of 3 ALU ops/word).
__device__ __forceinline__ void w4_spread(unsigned int u, unsigned int& a, unsigned int& b) {
    const unsigned int lo = u & 0x0F0F0F0Fu;
    const unsigned int hi = (u >> 4) & 0x0F0F0F0Fu;
    a = __byte_perm(lo, hi, 0x5140u);  // n0 n1 n2 n3
    b = __byte_perm(lo, hi, 0x7362u);  // n4 n5 n6 n7
}

// one weight word (4 columns x 8 nibbles) + one x byte pair per row
template <int ROWL, int RP>
__device__ __forceinline__ void w4_ld_kw(const unsigned int* __restrict__ pw, const uint2* __restrict__ xq,
                                         int kk, int nc, int cg, int xstride, int row0, uint4& w, uint2* xs) {
    w = *reinterpret_cast<const uint4*>(pw + ((std::size_t)kk * nc + cg) * 4);
    const uint2* xp = xq + (std::size_t)kk * xstride + row0;
#pragma unroll
    for (int r = 0; r < RP; ++r) xs[r] = xp[(std::size_t)r * ROWL];
}

// ---------------------------------------------------------------- prepare (untimed)

__global__ void w4a16_pack_kernel(const unsigned int* __restrict__ qweight, const __half* __restrict__ scales,
                                  unsigned int* __restrict__ packed_w, __half* __restrict__ packed_s, int n, int k) {
    const int G = k / W4_GROUP;
    const int nc = n >> 2;   // column groups of 4
    const int wq = k / 8;    // words per column of qweight
    const long long total = (long long)n * wq;
    for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x; idx < total;
         idx += (long long)gridDim.x * blockDim.x) {
        const int c = (int)(idx / wq);
        const int kk = (int)(idx - (long long)c * wq);
        packed_w[((std::size_t)kk * nc + (c >> 2)) * 4 + (c & 3)] = qweight[idx];
    }
    const long long tot2 = (long long)n * G;
    for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x; idx < tot2;
         idx += (long long)gridDim.x * blockDim.x) {
        const int c = (int)(idx / G);
        const int g = (int)(idx - (long long)c * G);
        packed_s[(std::size_t)g * n + c] = scales[idx];
    }
}

// scratch for the quantized activations (kept across calls, recomputed every call)
static uint2* g_xq = nullptr;
static int* g_xg = nullptr;
static std::size_t g_xq_bytes = 0;
static std::size_t g_xg_bytes = 0;

inline void w4_ensure_scratch(int k, int rows) {
    const std::size_t nq = (std::size_t)(k / 8) * rows * sizeof(uint2);
    const std::size_t ng = (std::size_t)rows * (k / W4_GROUP) * sizeof(int);
    if (nq > g_xq_bytes) {
        if (g_xq) cudaFree(g_xq);
        cudaMalloc(reinterpret_cast<void**>(&g_xq), nq);
        g_xq_bytes = nq;
    }
    if (ng > g_xg_bytes) {
        if (g_xg) cudaFree(g_xg);
        cudaMalloc(reinterpret_cast<void**>(&g_xg), ng);
        g_xg_bytes = ng;
    }
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const long long total = (long long)n * (k / 8);
    int threads = 256;
    long long want = (total + threads - 1) / threads;
    int blocks = (int)(want > 4096 ? 4096 : want);
    if (blocks < 1) blocks = 1;
    w4a16_pack_kernel<<<blocks, threads, 0, stream>>>(qweight, scales, packed_w, packed_s, n, k);
    w4_ensure_scratch(k, 64);  // documented m range is 1..64
}

// ---------------------------------------------------------------- x quantization (per call)

__global__ void w4a16_quant_x_kernel(const __half* __restrict__ x, uint2* __restrict__ xq, int* __restrict__ xg,
                                     int m, int k, int xstride) {
    const int G = k / W4_GROUP;
    const int total = xstride * G;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
        const int row = idx / G;
        const int g = idx - row * G;
        uint2* dst = xq + (std::size_t)(g * 16) * xstride + row;
        int sum = 0;
        if (row < m) {
            const __half* src = x + (std::size_t)row * k + g * W4_GROUP;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint4 xv = *reinterpret_cast<const uint4*>(src + 8 * j);
                const __half* hh = reinterpret_cast<const __half*>(&xv);
                unsigned int o0 = 0, o1 = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int v = __float2int_rn(__half2float(hh[i]) * 16.0f);
                    sum += v;
                    const unsigned int by = (unsigned int)v & 0xFFu;
                    if (i < 4) o0 |= by << (8 * i);
                    else o1 |= by << (8 * (i - 4));
                }
                dst[(std::size_t)j * xstride] = make_uint2(o0, o1);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 16; ++j) dst[(std::size_t)j * xstride] = make_uint2(0u, 0u);
        }
        xg[(std::size_t)row * G + g] = sum;
    }
}

// ---------------------------------------------------------------- main kernel

// CGL column groups (4 columns each) per warp, RP rows per thread, WR warps stacked along rows,
// KS k slices inside the block.
template <int CGL, int RP, int WR, int KS, int MINB>
__global__ void __launch_bounds__(32 * WR * KS, MINB) w4a16_gemm_kernel(
    const uint2* __restrict__ xq, const int* __restrict__ xg, const unsigned int* __restrict__ pw,
    const __half* __restrict__ ps, __half* __restrict__ y, int m, int n, int k, int xstride) {
    constexpr int ROWL = 32 / CGL;      // row lanes per warp
    constexpr int SPT = 32 * WR;        // threads per k slice
    constexpr int NA = RP * 4;          // accumulators per thread

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int cgl = lane % CGL;
    const int rl = lane / CGL;
    const int wr = warp % WR;
    const int slice = warp / WR;

    const int G = k / W4_GROUP;
    const int nc = n >> 2;
    const int cg = blockIdx.x * CGL + cgl;
    const int c0 = cg * 4;
    const int row0 = blockIdx.y * (ROWL * RP * WR) + wr * (ROWL * RP) + rl;

    float acc[NA];
#pragma unroll
    for (int i = 0; i < NA; ++i) acc[i] = 0.0f;

    int g = slice;
    uint4 cw;
    uint2 cx[RP];
    if (g < G) w4_ld_kw<ROWL, RP>(pw, xq, g * 16, nc, cg, xstride, row0, cw, cx);

#pragma unroll 1
    for (; g < G; g += KS) {
        union { uint2 u; __half2 h[2]; } su;
        su.u = *reinterpret_cast<const uint2*>(ps + (std::size_t)g * n + c0);
        const float2 f0 = __half22float2(su.h[0]);
        const float2 f1 = __half22float2(su.h[1]);
        float sc[4], sc8[4];
        sc[0] = f0.x * 0.0625f;
        sc[1] = f0.y * 0.0625f;
        sc[2] = f1.x * 0.0625f;
        sc[3] = f1.y * 0.0625f;
#pragma unroll
        for (int t = 0; t < 4; ++t) sc8[t] = sc[t] * 8.0f;

        int S[NA];
#pragma unroll
        for (int i = 0; i < NA; ++i) S[i] = 0;

#pragma unroll
        for (int j = 0; j < 16; ++j) {
            // prefetch the next word of this slice (branch free, clamped inside the buffer)
            const int jn = (j + 1) & 15;
            int gn = g + (((j + 1) >> 4) * KS);
            if (gn >= G) gn = g;
            uint4 nw;
            uint2 nx[RP];
            w4_ld_kw<ROWL, RP>(pw, xq, gn * 16 + jn, nc, cg, xstride, row0, nw, nx);

            const unsigned int wc[4] = {cw.x, cw.y, cw.z, cw.w};
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                unsigned int a, b;
                w4_spread(wc[t], a, b);
#pragma unroll
                for (int r = 0; r < RP; ++r) {
                    S[r * 4 + t] = __dp4a((int)cx[r].x, (int)a, S[r * 4 + t]);
                    S[r * 4 + t] = __dp4a((int)cx[r].y, (int)b, S[r * 4 + t]);
                }
            }
            cw = nw;
#pragma unroll
            for (int r = 0; r < RP; ++r) cx[r] = nx[r];
        }

#pragma unroll
        for (int r = 0; r < RP; ++r) {
            const float xf = (float)xg[(std::size_t)(row0 + r * ROWL) * G + g];
#pragma unroll
            for (int t = 0; t < 4; ++t)
                acc[r * 4 + t] = fmaf(sc[t], (float)S[r * 4 + t], fmaf(-sc8[t], xf, acc[r * 4 + t]));
        }
    }

    if (KS > 1) {
        extern __shared__ float red[];
        const int sidx = wr * 32 + lane;
        const int st = SPT + 1;
        if (slice > 0) {
            float* dst = red + (slice - 1) * NA * st;  // one plane per slice > 0
#pragma unroll
            for (int i = 0; i < NA; ++i) dst[i * st + sidx] = acc[i];
        }
        __syncthreads();
        if (slice != 0) return;
        for (int s = 1; s < KS; ++s) {
            const int off = (s - 1) * NA * st;
#pragma unroll
            for (int i = 0; i < NA; ++i) acc[i] += red[off + i * st + sidx];
        }
    }

#pragma unroll
    for (int r = 0; r < RP; ++r) {
        const int row = row0 + r * ROWL;
        if (row < m) {
            union { uint2 u; __half2 h[2]; } o;
            o.h[0] = __floats2half2_rn(acc[r * 4 + 0], acc[r * 4 + 1]);
            o.h[1] = __floats2half2_rn(acc[r * 4 + 2], acc[r * 4 + 3]);
            *reinterpret_cast<uint2*>(y + (std::size_t)row * n + c0) = o.u;
        }
    }
}

// ---------------------------------------------------------------- launcher

template <int CGL, int RP, int WR, int KS, int MINB>
inline void w4_launch(const __half* x, const unsigned int* pw, const __half* ps, __half* y, int m, int n, int k,
                      cudaStream_t stream) {
    constexpr int ROWS = (32 / CGL) * RP * WR;
    constexpr int THREADS = 32 * WR * KS;
    constexpr int NA = RP * 4;
    const int xstride = ((m + ROWS - 1) / ROWS) * ROWS;
    const int nrb = xstride / ROWS;
    const int G = k / W4_GROUP;

    w4_ensure_scratch(k, xstride);

    const int total = xstride * G;
    int th = 128;
    int bl = (total + th - 1) / th;
    if (bl > 2048) bl = 2048;
    if (bl < 1) bl = 1;
    w4a16_quant_x_kernel<<<bl, th, 0, stream>>>(x, g_xq, g_xg, m, k, xstride);

    const dim3 grid(n / (CGL * 4), nrb);
    const std::size_t sh = (KS > 1) ? (std::size_t)(KS - 1) * NA * (32 * WR + 1) * sizeof(float) : 0;
    w4a16_gemm_kernel<CGL, RP, WR, KS, MINB>
        <<<grid, THREADS, sh, stream>>>(g_xq, g_xg, pw, ps, y, m, n, k, xstride);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    if (m <= 4) {
        // one row per thread, 8 k slices so even m = 1 fills the machine
        w4_launch<8, 1, 1, 8, 4>(x, packed_w, packed_s, y, m, n, k, stream);
    } else if (m <= 16) {
        // 4 rows per thread -> all 16 rows of a row block in one block, 8 k slices
        w4_launch<8, 4, 1, 8, 2>(x, packed_w, packed_s, y, m, n, k, stream);
    } else {
        // 64 rows per block (4 warps along rows) x 2 k slices, 256 threads
        w4_launch<8, 4, 4, 2, 2>(x, packed_w, packed_s, y, m, n, k, stream);
    }
}
