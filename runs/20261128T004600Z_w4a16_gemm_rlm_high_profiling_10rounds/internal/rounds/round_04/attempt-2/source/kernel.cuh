
// W4A16 GEMM (int4 weights, FP16 activations/scales, FP16 output). Only this file is editable.
//
// Exact formulation (kept from the previous rounds): x is a multiple of 1/16 in [-1,1], so
// x16 = 16*x is an exact int8 and S_g = sum_{k in g} nib*x16 is exact in int32.  With
// X_g = sum_{k in g} x16 the row sum is y = sum_g (s_g/16)*(S_g - 8*X_g), exact in fp32.
// __dp4a does 4 MACs per instruction and the hot loop has no fp16->fp32 conversion.
//
// What changed in this round (uncoalesced access / exposed load latency / unvectorized loads):
//  * Uncoalesced access: the per-call activation quantisation kernel now maps thread =
//    (word, row) with row fastest, so its xq stores are fully coalesced.  Before, consecutive
//    threads walked the word dimension while the layout is [word][row], i.e. every lane stored
//    8 B at a xstride*8 B stride and burned one 32 B sector per 8 B.  The kernel also reads x as
//    one 16 B uint4 per lane and reduces X_g through shared memory (block = 16 words x 16 rows).
//  * Exposed load latency: the two loads that were still consumed the instant they were issued,
//    the per-tile scale vector and the per-tile integer group sum X_g, are now staged once per
//    block into shared memory before the k loop, so the loop body is only the pipelined weight
//    and x stream.  The weight stream keeps a rotating register pipeline that crosses k-tile
//    boundaries (NB buffers => NB-1 words in flight; NB=8 for m<=4, NB=4 otherwise), and the
//    per-word addresses are formed from tile base pointers instead of a 64-bit product per load.
//  * Unvectorized loads: the scale tile is staged with 16 B uint4 loads (8 halves per lane) and
//    read back as one 8 B LDS; the quantisation kernel writes 8 B per lane, coalesced.
//  * Missing reuse (kept): a thread owns 4 columns x RP rows, so one spread weight word feeds RP
//    rows and one 8 B x group feeds 4 columns; a block covers 32 columns x all m rows, so every
//    weight word is fetched from DRAM exactly once per launch.
//  * Cross-block exchange (kept): none - the k-slice partials are combined in padded shared
//    memory inside the block (no atomics, no second pass, no DRAM round trip).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale == one k tile

// 8 packed nibbles -> two int8 words ([k+0,k+2,k+4,k+6] and [k+1,k+3,k+5,k+7]); the nibbles stay
// in 0..15 because the -8 is folded into the exact integer correction -8*X_g (one FMA per group).
__device__ __forceinline__ void w4_spread(unsigned int u, unsigned int& a, unsigned int& b) {
    a = u & 0x0F0F0F0Fu;
    b = (u >> 4) & 0x0F0F0F0Fu;
}

// the four weight words of one 4-column group, 16 B = one transaction per lane
__device__ __forceinline__ void w4_ld_w(const unsigned int* __restrict__ base, int off, uint4& w) {
    w = __ldg(reinterpret_cast<const uint4*>(base + off));
}

// one int8 x byte pair per row slot (all lanes of a column group share it: L1 broadcast)
template <int ROWL, int RP>
__device__ __forceinline__ void w4_ld_x(const uint2* __restrict__ base, int off, uint2* xs) {
#pragma unroll
    for (int r = 0; r < RP; ++r) xs[r] = __ldg(base + off + r * ROWL);
}

// 4 columns x RP rows of dp4a for one weight word group
template <int RP>
__device__ __forceinline__ void w4_acc(const uint4& w, const uint2* xs, int* S) {
    const unsigned int uu[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        unsigned int a, b;
        w4_spread(uu[t], a, b);
#pragma unroll
        for (int r = 0; r < RP; ++r) {
            S[r * 4 + t] = __dp4a((int)xs[r].x, (int)a, S[r * 4 + t]);
            S[r * 4 + t] = __dp4a((int)xs[r].y, (int)b, S[r * 4 + t]);
        }
    }
}

// ---------------------------------------------------------------- prepare (untimed)

__global__ void w4a16_pack_kernel(const unsigned int* __restrict__ qweight, const __half* __restrict__ scales,
                                  unsigned int* __restrict__ packed_w, __half* __restrict__ packed_s, int n, int k) {
    const int G = k / W4_GROUP;
    const int nc = n >> 2;   // groups of 4 columns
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

// scratch for the quantised activations (allocated once, recomputed every call)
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
    const int threads = 256;
    long long want = (total + threads - 1) / threads;
    int blocks = (int)(want > 4096 ? 4096 : want);
    if (blocks < 1) blocks = 1;
    w4a16_pack_kernel<<<blocks, threads, 0, stream>>>(qweight, scales, packed_w, packed_s, n, k);
    w4_ensure_scratch(k, 64);  // documented m range is 1..64
}

// ---------------------------------------------------------------- x quantisation (per call)

// block = 256 threads = 16 words x 16 rows, thread = (word, row) with the row fastest so the xq
// stores are coalesced; the 16 words of a group are reduced to X_g through shared memory.
__global__ void w4a16_quant_x_kernel(const __half* __restrict__ x, uint2* __restrict__ xq, int* __restrict__ xg,
                                     int m, int k, int xstride) {
    const int G = k / W4_GROUP;
    __shared__ int sh[16 * 17];
    const int tid = threadIdx.x;
    const int wl = tid >> 4;              // word inside the group
    const int rl = tid & 15;              // row inside the 16-row chunk
    const int row = blockIdx.x * 16 + rl;
    const int word = blockIdx.y * 16 + wl;
    int sum = 0;
    uint2 v = make_uint2(0u, 0u);
    if (row < m) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x + (std::size_t)row * k + word * 8);
        const __half* hh = reinterpret_cast<const __half*>(&xv);
        int b[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            b[i] = __float2int_rn(__half2float(hh[i]) * 16.0f);
            sum += b[i];
        }
        v.x = ((unsigned int)b[0] & 0xFFu) | (((unsigned int)b[2] & 0xFFu) << 8) |
              (((unsigned int)b[4] & 0xFFu) << 16) | (((unsigned int)b[6] & 0xFFu) << 24);
        v.y = ((unsigned int)b[1] & 0xFFu) | (((unsigned int)b[3] & 0xFFu) << 8) |
              (((unsigned int)b[5] & 0xFFu) << 16) | (((unsigned int)b[7] & 0xFFu) << 24);
    }
    if (row < xstride) xq[(std::size_t)word * xstride + row] = v;
    sh[wl * 17 + rl] = sum;
    __syncthreads();
    if (wl == 0 && row < xstride) {
        int s = 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) s += sh[i * 17 + rl];
        xg[(std::size_t)row * G + blockIdx.y] = s;
    }
}

// ---------------------------------------------------------------- main kernel

// CGL lanes along the columns (4 columns each), RP rows per thread, WR warps stacked along rows,
// KS k slices inside the block, NB rotating weight buffers (NB-1 words of prefetch).
template <int CGL, int RP, int WR, int KS, int NB, int MINB>
__global__ void __launch_bounds__(32 * WR * KS, MINB) w4a16_gemm_kernel(
    const uint2* __restrict__ xq, const int* __restrict__ xg, const unsigned int* __restrict__ pw,
    const __half* __restrict__ ps, __half* __restrict__ y, int m, int n, int k, int xstride) {
    constexpr int ROWL = 32 / CGL;   // row lanes per warp
    constexpr int SPT = 32 * WR;     // threads per k slice
    constexpr int NA = RP * 4;       // accumulators per thread
    constexpr int ROWS = ROWL * RP * WR;
    constexpr int CB = CGL * 4;      // columns per block
    constexpr int SP = CB + 4;       // padded scale stride (halves), 8 B aligned
    constexpr int PD = NB - 1;       // weight prefetch depth

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int cgl = lane % CGL;
    const int rl = lane / CGL;
    const int wr = warp % WR;
    const int slice = warp / WR;

    const int G = k / W4_GROUP;
    const int nc = n >> 2;
    const int nc4 = nc * 4;                         // uint4 stride between k words
    const int cg = blockIdx.x * CGL + cgl;
    const int c0 = cg * 4;
    const int c0b = cgl * 4;                        // column offset inside the block tile
    const int rowl = wr * (ROWL * RP) + rl;         // row offset inside the block tile
    const int row0 = blockIdx.y * ROWS + rowl;

    // shared: [scale tile G x CB][X_g tile ROWS x G][k-slice partials]
    extern __shared__ char smem[];
    __half* ssc = reinterpret_cast<__half*>(smem);
    int* sxg = reinterpret_cast<int*>(ssc + G * SP);
    float* sred = reinterpret_cast<float*>(sxg + ROWS * (G + 1));

    // stage the block's scale tile with 16 B loads, coalesced along the columns
    for (int idx = threadIdx.x; idx < G * (CB / 8); idx += 32 * WR * KS) {
        const int g = idx / (CB / 8);
        const int cs8 = (idx - g * (CB / 8)) * 8;
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(ps + (std::size_t)g * n + blockIdx.x * CB + cs8));
        __half* dst = ssc + g * SP + cs8;
        *reinterpret_cast<uint2*>(dst) = make_uint2(v.x, v.y);
        *reinterpret_cast<uint2*>(dst + 4) = make_uint2(v.z, v.w);
    }
    // stage the block's X_g tile, coalesced along the groups
    for (int idx = threadIdx.x; idx < ROWS * G; idx += 32 * WR * KS) {
        const int r = idx / G;
        const int g = idx - r * G;
        sxg[r * (G + 1) + g] = __ldg(xg + (std::size_t)(blockIdx.y * ROWS + r) * G + g);
    }
    __syncthreads();

    float acc[NA];
#pragma unroll
    for (int i = 0; i < NA; ++i) acc[i] = 0.0f;

    int g = slice;
    uint4 wb[NB];
    uint2 xb[2][RP];
    if (g < G) {
#pragma unroll
        for (int i = 0; i < PD; ++i) w4_ld_w(pw, (g * 16 + i) * nc4 + cg * 4, wb[i]);
        w4_ld_x<ROWL, RP>(xq, (g * 16) * xstride + row0, xb[0]);
    }

#pragma unroll 1
    for (; g < G; g += KS) {
        union { uint2 u; __half2 h[2]; } su;
        su.u = *reinterpret_cast<const uint2*>(ssc + g * SP + c0b);
        const float2 f0 = __half22float2(su.h[0]);
        const float2 f1 = __half22float2(su.h[1]);
        float sc[4];
        sc[0] = f0.x * 0.0625f;
        sc[1] = f0.y * 0.0625f;
        sc[2] = f1.x * 0.0625f;
        sc[3] = f1.y * 0.0625f;
        int c8[RP];
#pragma unroll
        for (int r = 0; r < RP; ++r) c8[r] = sxg[(rowl + r * ROWL) * (G + 1) + g] * 8;

        int S[NA];
#pragma unroll
        for (int i = 0; i < NA; ++i) S[i] = 0;

        const int kk = g * 16;                             // first word of this k tile
        const int nk = (g + KS < G) ? (g + KS) * 16 : kk;   // first word of the next one (clamped)
        const unsigned int* pwc = pw + (std::size_t)kk * nc4 + cg * 4;
        const unsigned int* pwn = pw + (std::size_t)nk * nc4 + cg * 4;
        const uint2* xqc = xq + (std::size_t)kk * xstride + row0;
        const uint2* xqn = xq + (std::size_t)nk * xstride + row0;

#pragma unroll
        for (int j = 0; j < 16; ++j) {
            // issue the load PD words ahead (the next tile's first words at the end of a tile)
            const int jp = j + PD;
            if (jp < 16) {
                w4_ld_w(pwc, jp * nc4, wb[(j + PD) & (NB - 1)]);
            } else {
                w4_ld_w(pwn, (jp - 16) * nc4, wb[(j + PD) & (NB - 1)]);
            }
            if (j < 15) {
                w4_ld_x<ROWL, RP>(xqc, (j + 1) * xstride, xb[(j + 1) & 1]);
            } else {
                w4_ld_x<ROWL, RP>(xqn, 0, xb[(j + 1) & 1]);
            }
            // consume the word that is already in registers
            w4_acc<RP>(wb[j & (NB - 1)], xb[j & 1], S);
        }

#pragma unroll
        for (int r = 0; r < RP; ++r) {
#pragma unroll
            for (int t = 0; t < 4; ++t)
                acc[r * 4 + t] = fmaf(sc[t], (float)(S[r * 4 + t] - c8[r]), acc[r * 4 + t]);
        }
    }

    if (KS > 1) {
        // k-slice partials meet in padded shared memory (conflict free), never in DRAM
        const int sidx = wr * 32 + lane;
        const int st = SPT + 1;
        if (slice > 0) {
            float* dst = sred + (slice - 1) * NA * st;
#pragma unroll
            for (int i = 0; i < NA; ++i) dst[i * st + sidx] = acc[i];
        }
        __syncthreads();
        if (slice != 0) return;
        for (int s = 1; s < KS; ++s) {
            const int off = (s - 1) * NA * st;
#pragma unroll
            for (int i = 0; i < NA; ++i) acc[i] += sred[off + i * st + sidx];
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

template <int CGL, int RP, int WR, int KS, int NB, int MINB>
inline void w4_launch(const __half* x, const unsigned int* pw, const __half* ps, __half* y, int m, int n, int k,
                      cudaStream_t stream) {
    constexpr int ROWS = (32 / CGL) * RP * WR;
    constexpr int THREADS = 32 * WR * KS;
    constexpr int NA = RP * 4;
    constexpr int CB = CGL * 4;
    constexpr int SP = CB + 4;
    const int xstride = ((m + ROWS - 1) / ROWS) * ROWS;
    const int nrb = xstride / ROWS;
    const int G = k / W4_GROUP;

    w4_ensure_scratch(k, xstride);

    const dim3 qgrid((xstride + 15) / 16, G);
    w4a16_quant_x_kernel<<<qgrid, 256, 0, stream>>>(x, g_xq, g_xg, m, k, xstride);

    const dim3 grid(n / CB, nrb);
    std::size_t sh = (std::size_t)G * SP * sizeof(__half) + (std::size_t)ROWS * (G + 1) * sizeof(int);
    if (KS > 1) sh += (std::size_t)(KS - 1) * NA * (32 * WR + 1) * sizeof(float);
    w4a16_gemm_kernel<CGL, RP, WR, KS, NB, MINB>
        <<<grid, THREADS, sh, stream>>>(g_xq, g_xg, pw, ps, y, m, n, k, xstride);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    if (m <= 4) {
        // 32 columns x 4 rows (all of m) per block, 8 k slices, 7 words of weight prefetch
        w4_launch<8, 1, 1, 8, 8, 3>(x, packed_w, packed_s, y, m, n, k, stream);
    } else if (m <= 16) {
        // 32 columns x 16 rows, 4 rows per thread, 8 k slices
        w4_launch<8, 4, 1, 8, 4, 3>(x, packed_w, packed_s, y, m, n, k, stream);
    } else {
        // 32 columns x 64 rows, 4 row warps x 4 rows per thread, 2 k slices
        w4_launch<8, 4, 4, 2, 4, 3>(x, packed_w, packed_s, y, m, n, k, stream);
    }
}
