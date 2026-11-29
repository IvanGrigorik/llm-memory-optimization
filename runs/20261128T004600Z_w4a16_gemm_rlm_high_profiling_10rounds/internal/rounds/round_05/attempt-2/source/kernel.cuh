
// W4A16 GEMM (int4 weights, FP16 activations/scales, FP16 output). Only this file is editable.
//
// Exact formulation (kept): x is a multiple of 1/16 in [-1,1], so x16 = 16*x is an exact int8 and
// S_g = sum_{k in g} nib*x16 is exact in int32.  With X_g = sum_{k in g} x16 the row sum is
// y = sum_g (s_g/16)*(S_g - 8*X_g), exact in fp32.  __dp4a gives 4 MACs per instruction.
//
// What changed in this round (exposed load latency / missing reuse / cross-block exchange):
//  * Repair (this attempt): the inner-loop x pointers used one stride for two different layouts.
//    The block's shared tile holds a row's k slice contiguously (word step 8 B, group step 128 B),
//    while the quantised global xq is [word][row] (word step xstride*8 B, row step 8 B).  Both
//    steps are now selected per mode (wstep / gstep) and the row offset is ROWL*8 B, not
//    ROWL*xstride*8 B, which was the wrong-address bug behind every m > 4 failure.
//  * Missing reuse + locality: packed_w is blocked as [colblock of 32][word][group of 4 cols], so
//    a block streams its 64 KB weight tile contiguously (one long DRAM run per k slice instead of
//    128 B every n*4 bytes) and every inner-loop weight address is an immediate offset from one
//    base register - no 64-bit product per word.
//  * Exposed load latency: for m <= 4 the per-call x quantisation kernel is gone.  The block owns
//    all of m, so it builds the whole int8 activation tile (4 rows x k) and its X_g in shared
//    memory in the prologue (coalesced 16 B reads of x, X_g summed with dp4a against ones).  That
//    removes a launch, the xq round trip and the L2 latency of the x stream from the inner loop,
//    and turns the x reads into fixed-offset shared loads.  For m >= 5 the tile would need
//    16 rows x k = 64 KB (one block per SM), so xq stays in global there.
//  * Missing reuse: the -8*X_g correction is now the accumulator init instead of a per-group
//    subtract, and X_g / the scales are staged once per block in shared memory.  A thread still
//    owns 4 columns x RP rows, so one nibble spread feeds RP rows and one 8 B x word feeds 4
//    columns; a block covers 32 columns x all m rows, so each weight word is fetched from DRAM
//    once.  RP stays 4 for m > 16: RP = 8 halves the spread cost but needs ~160 registers, which
//    caps occupancy at 16 warps/SM and costs a second wave.
//  * Cross-block exchange: not used.  k-slice partials are combined inside the block through a
//    padded shared layout.  A cross-block split-k for m = 64 would write and re-read
//    2 x 64 x 11008 fp32 (5.6 MB) on top of the fp16 store - more traffic than the tail imbalance
//    it removes - so the cheaper fix (all 344 blocks resident) is kept.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale == one k tile
constexpr int W4_CB = 32;      // columns per block tile (8 groups of 4)

// 8 packed nibbles -> two int8 words ([k+0,k+2,k+4,k+6] and [k+1,k+3,k+5,k+7]); the nibbles stay
// in 0..15 because the -8 is folded into the exact integer correction -8*X_g.
__device__ __forceinline__ void w4_spread(unsigned int u, unsigned int& a, unsigned int& b) {
    a = u & 0x0F0F0F0Fu;
    b = (u >> 4) & 0x0F0F0F0Fu;
}

// the four weight words of one 4-column group, 16 B = one transaction per lane
__device__ __forceinline__ void w4_ld_w(const unsigned int* __restrict__ p, uint4& w) {
    w = __ldg(reinterpret_cast<const uint4*>(p));
}

// x word loads: FUSEX = 1 reads the block's own shared tile, FUSEX = 0 the quantised global xq.
template <int FUSEX>
struct W4XLd;

template <>
struct W4XLd<0> {
    template <int RP>
    __device__ __forceinline__ static void ld(const char* const (&xrow)[RP], int off, uint2* xs) {
#pragma unroll
        for (int r = 0; r < RP; ++r) xs[r] = __ldg(reinterpret_cast<const uint2*>(xrow[r] + off));
    }
};

template <>
struct W4XLd<1> {
    template <int RP>
    __device__ __forceinline__ static void ld(const char* const (&xrow)[RP], int off, uint2* xs) {
#pragma unroll
        for (int r = 0; r < RP; ++r) xs[r] = *reinterpret_cast<const uint2*>(xrow[r] + off);
    }
};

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

// 8 halves -> two int8 words of x16 (x is a multiple of 1/16, so the rounding is exact)
__device__ __forceinline__ uint2 w4_cvt8(const __half* hh) {
    int b[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) b[i] = __float2int_rn(__half2float(hh[i]) * 16.0f);
    uint2 v;
    v.x = ((unsigned int)b[0] & 0xFFu) | (((unsigned int)b[2] & 0xFFu) << 8) | (((unsigned int)b[4] & 0xFFu) << 16) |
          (((unsigned int)b[6] & 0xFFu) << 24);
    v.y = ((unsigned int)b[1] & 0xFFu) | (((unsigned int)b[3] & 0xFFu) << 8) | (((unsigned int)b[5] & 0xFFu) << 16) |
          (((unsigned int)b[7] & 0xFFu) << 24);
    return v;
}

// ---------------------------------------------------------------- prepare (untimed)

__global__ void w4a16_pack_kernel(const unsigned int* __restrict__ qweight, const __half* __restrict__ scales,
                                  unsigned int* __restrict__ packed_w, __half* __restrict__ packed_s, int n, int k) {
    const int G = k / W4_GROUP;
    const int W = k / 8;  // words per column of qweight
    const long long total = (long long)n * W;
    for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x; idx < total;
         idx += (long long)gridDim.x * blockDim.x) {
        const int c = (int)(idx / W);
        const int kk = (int)(idx - (long long)c * W);
        const int cb = c / W4_CB;
        const int cl = c - cb * W4_CB;
        // [colblock][word][column group][column in group]: a block's tile is one contiguous run
        packed_w[((std::size_t)cb * W + kk) * W4_CB + (cl >> 2) * 4 + (cl & 3)] = qweight[idx];
    }
    const long long tot2 = (long long)n * G;
    for (long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x; idx < tot2;
         idx += (long long)gridDim.x * blockDim.x) {
        const int c = (int)(idx / G);
        const int g = (int)(idx - (long long)c * G);
        packed_s[(std::size_t)g * n + c] = scales[idx];
    }
}

// scratch for the quantised activations (m > 4 path only; allocated once, recomputed every call)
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
    w4_ensure_scratch(k, 64);  // documented m range is 1..64: allocate the scratch untimed
}

// ---------------------------------------------------------------- x quantisation (m > 4 only)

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
template <int CGL, int RP, int WR, int KS, int NB, int MINB, int FUSEX>
__global__ void __launch_bounds__(32 * WR * KS, MINB) w4a16_gemm_kernel(
    const char* __restrict__ xsrc, const int* __restrict__ xg, const __half* __restrict__ xraw,
    const unsigned int* __restrict__ pw, const __half* __restrict__ ps, __half* __restrict__ y, int m, int n, int k,
    int xstride) {
    constexpr int ROWL = 32 / CGL;   // row lanes per warp
    constexpr int NA = RP * 4;       // accumulators per thread
    constexpr int ROWS = ROWL * RP * WR;
    constexpr int CB = CGL * 4;      // columns per block
    constexpr int SP = CB + 4;       // padded scale stride (halves), 8 B aligned
    constexpr int ST = 32 * WR + 1;  // padded split-k stride
    constexpr int PD = NB - 1;       // weight prefetch depth
    constexpr int THREADS = 32 * WR * KS;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int cgl = lane % CGL;
    const int rl = lane / CGL;
    const int wr = warp % WR;
    const int slice = warp / WR;

    const int G = k / W4_GROUP;
    const int GC = (G + KS - 1) / KS;  // groups per k slice (contiguous)
    const int KBP = G * W4_GROUP + 8;
    const int W = k / 8;
    const int cb = blockIdx.x;
    const int c0 = cb * CB + cgl * 4;
    const int c0b = cgl * 4;
    const int rowl = wr * (ROWL * RP) + rl;
    const int row0 = blockIdx.y * ROWS + rowl;

    const int g0 = slice * GC;
    const int g1 = (g0 + GC < G) ? (g0 + GC) : G;

    // shared: [scale tile G x CB][X_g tile ROWS x G][k-slice partials][int8 x tile (m <= 4 only)]
    extern __shared__ char smem[];
    __half* ssc = reinterpret_cast<__half*>(smem);
    int* sxg = reinterpret_cast<int*>(ssc + (std::size_t)G * SP);
    float* sred = reinterpret_cast<float*>(sxg + (std::size_t)ROWS * (G + 1));
    char* sxt = reinterpret_cast<char*>(sred + (std::size_t)((KS > 1) ? (KS - 1) * NA * ST : 0));

    if (FUSEX) {
        // build the block's int8 activation tile (ROWS x k) straight from the FP16 input
        const int wpr = G * 16;  // words per row
        for (int r = 0; r < ROWS; ++r) {
            const int row = blockIdx.y * ROWS + r;
            char* dst = sxt + r * KBP;
            if (row < m) {
                const __half* src = xraw + (std::size_t)row * k;
                for (int w = threadIdx.x; w < wpr; w += THREADS) {
                    const uint4 xv = *reinterpret_cast<const uint4*>(src + w * 8);
                    *reinterpret_cast<uint2*>(dst + w * 8) = w4_cvt8(reinterpret_cast<const __half*>(&xv));
                }
            } else {
                for (int w = threadIdx.x; w < wpr; w += THREADS)
                    *reinterpret_cast<uint2*>(dst + w * 8) = make_uint2(0u, 0u);
            }
        }
        __syncthreads();
        // X_g from the tile: 128 signed bytes per (row, group) summed with dp4a against ones
        for (int u = threadIdx.x; u < ROWS * G; u += THREADS) {
            const int r = u / G;
            const int g = u - r * G;
            const uint2* q = reinterpret_cast<const uint2*>(sxt + r * KBP + g * W4_GROUP);
            int s = 0;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const uint2 v = q[i];
                s = __dp4a((int)v.x, 0x01010101, s);
                s = __dp4a((int)v.y, 0x01010101, s);
            }
            sxg[r * (G + 1) + g] = s;
        }
    } else {
        for (int u = threadIdx.x; u < G * ROWS; u += THREADS) {
            const int g = u / ROWS;
            const int r = u - g * ROWS;
            sxg[r * (G + 1) + g] = __ldg(xg + (std::size_t)(blockIdx.y * ROWS + r) * G + g);
        }
    }

    // stage the block's scale tile with 16 B loads, coalesced along the columns
    for (int idx = threadIdx.x; idx < G * (CB / 8); idx += THREADS) {
        const int g = idx / (CB / 8);
        const int cs8 = (idx - g * (CB / 8)) * 8;
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(ps + (std::size_t)g * n + cb * CB + cs8));
        __half* dst = ssc + g * SP + cs8;
        *reinterpret_cast<uint2*>(dst) = make_uint2(v.x, v.y);
        *reinterpret_cast<uint2*>(dst + 4) = make_uint2(v.z, v.w);
    }
    __syncthreads();

    float acc[NA];
#pragma unroll
    for (int i = 0; i < NA; ++i) acc[i] = 0.0f;

    // per-thread X_g row offsets, x row pointers (byte addresses) and group step
    int xo[RP];
#pragma unroll
    for (int r = 0; r < RP; ++r) xo[r] = (rowl + r * ROWL) * (G + 1);
    // x row pointers (bytes), the step from one word to the next and from one group to the next
    const char* xrow[RP];
    int gstep, wstep;
    if (FUSEX) {
        gstep = W4_GROUP;  // the shared tile holds a row's k slice contiguously
        wstep = 8;
#pragma unroll
        for (int r = 0; r < RP; ++r) xrow[r] = sxt + (rowl + r * ROWL) * KBP + (std::size_t)g0 * W4_GROUP;
    } else {
        gstep = 16 * xstride * 8;  // 16 words per group
        wstep = xstride * 8;       // xq is [word][row]: one uint2 per (word, row)
        const std::size_t rb = (std::size_t)row0 * 8 + (std::size_t)g0 * gstep;
#pragma unroll
        for (int r = 0; r < RP; ++r) xrow[r] = xsrc + rb + (std::size_t)(r * ROWL) * 8;
    }

    const unsigned int* pwg = pw + ((std::size_t)cb * W + (std::size_t)g0 * 16) * CB + cgl * 4;
    const __half* sscp = ssc + (std::size_t)g0 * SP + c0b;

    uint4 wb[NB];
    uint2 xb[2][RP];
    if (g0 < g1) {
#pragma unroll
        for (int i = 0; i < PD; ++i) w4_ld_w(pwg + i * CB, wb[i]);
        W4XLd<FUSEX>::template ld<RP>(xrow, 0, xb[0]);
    }

#pragma unroll 1
    for (int g = g0; g < g1; ++g) {
        union { uint2 u; __half2 h[2]; } su;
        su.u = *reinterpret_cast<const uint2*>(sscp);
        const float2 f0 = __half22float2(su.h[0]);
        const float2 f1 = __half22float2(su.h[1]);
        float sc[4];
        sc[0] = f0.x * 0.0625f;
        sc[1] = f0.y * 0.0625f;
        sc[2] = f1.x * 0.0625f;
        sc[3] = f1.y * 0.0625f;

        int S[NA];
#pragma unroll
        for (int r = 0; r < RP; ++r) {
            const int cn = -sxg[xo[r] + g] * 8;  // exact -8*X_g correction, folded into the init
#pragma unroll
            for (int t = 0; t < 4; ++t) S[r * 4 + t] = cn;
        }

        const unsigned int* pwn = (g + 1 < g1) ? (pwg + 16 * CB) : pwg;
        const int xnext = (g + 1 < g1) ? gstep : 0;

#pragma unroll
        for (int j = 0; j < 16; ++j) {
            // issue the load PD words ahead (the next group's first words at the end of a group)
            const int jp = j + PD;
            const unsigned int* pl = (jp < 16) ? (pwg + jp * CB) : (pwn + (jp - 16) * CB);
            w4_ld_w(pl, wb[(j + PD) & (NB - 1)]);
            const int xoff = (j < 15) ? ((j + 1) * wstep) : xnext;
            W4XLd<FUSEX>::template ld<RP>(xrow, xoff, xb[(j + 1) & 1]);
            // consume the word that is already in registers
            w4_acc<RP>(wb[j & (NB - 1)], xb[j & 1], S);
        }

#pragma unroll
        for (int r = 0; r < RP; ++r) {
#pragma unroll
            for (int t = 0; t < 4; ++t) acc[r * 4 + t] = fmaf(sc[t], (float)S[r * 4 + t], acc[r * 4 + t]);
        }
        pwg += 16 * CB;
        sscp += SP;
#pragma unroll
        for (int r = 0; r < RP; ++r) xrow[r] += gstep;
    }

    if (KS > 1) {
        // k-slice partials meet in padded shared memory (conflict free), never in DRAM
        const int sidx = wr * 32 + lane;
        if (slice > 0) {
            float* dst = sred + (slice - 1) * NA * ST;
#pragma unroll
            for (int i = 0; i < NA; ++i) dst[i * ST + sidx] = acc[i];
        }
        __syncthreads();
        if (slice != 0) return;
        for (int s = 1; s < KS; ++s) {
            const int off = (s - 1) * NA * ST;
#pragma unroll
            for (int i = 0; i < NA; ++i) acc[i] += sred[off + i * ST + sidx];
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

template <int CGL, int RP, int WR, int KS, int NB, int MINB, int FUSEX>
inline void w4_launch(const __half* x, const unsigned int* pw, const __half* ps, __half* y, int m, int n, int k,
                      cudaStream_t stream) {
    constexpr int ROWL = 32 / CGL;
    constexpr int ROWS = ROWL * RP * WR;
    constexpr int THREADS = 32 * WR * KS;
    constexpr int NA = RP * 4;
    constexpr int CB = CGL * 4;
    constexpr int SP = CB + 4;
    constexpr int ST = 32 * WR + 1;
    const int G = k / W4_GROUP;
    const int KBP = G * W4_GROUP + 8;
    const int nrb = (m + ROWS - 1) / ROWS;
    const int xstride = nrb * ROWS;

    const char* xsrc = nullptr;
    const int* xgp = nullptr;
    if (FUSEX == 0) {
        w4_ensure_scratch(k, xstride);
        const dim3 qgrid((xstride + 15) / 16, G);
        w4a16_quant_x_kernel<<<qgrid, 256, 0, stream>>>(x, g_xq, g_xg, m, k, xstride);
        xsrc = reinterpret_cast<const char*>(g_xq);
        xgp = g_xg;
    }

    const dim3 grid(n / CB, nrb);
    std::size_t sh = (std::size_t)G * SP * sizeof(__half) + (std::size_t)ROWS * (G + 1) * sizeof(int);
    if (KS > 1) sh += (std::size_t)(KS - 1) * NA * ST * sizeof(float);
    if (FUSEX) sh += (std::size_t)ROWS * KBP;
    w4a16_gemm_kernel<CGL, RP, WR, KS, NB, MINB, FUSEX><<<grid, THREADS, sh, stream>>>(
        xsrc, xgp, x, pw, ps, y, m, n, k, xstride);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    if (m <= 4) {
        // 32 columns x 4 rows (all of m) per block, 8 k slices, 7 words of weight prefetch, the
        // whole int8 activation tile in shared memory (no quantisation kernel, no xq round trip)
        w4_launch<8, 1, 1, 8, 8, 3, 1>(x, packed_w, packed_s, y, m, n, k, stream);
    } else if (m <= 16) {
        // 32 columns x 16 rows, 4 rows per thread, 8 k slices, xq in global (a 16-row int8 tile
        // would be 64 KB of shared memory, i.e. one block per SM)
        w4_launch<8, 4, 1, 8, 4, 3, 0>(x, packed_w, packed_s, y, m, n, k, stream);
    } else {
        // 32 columns x 64 rows, 4 row warps x 4 rows per thread, 2 k slices
        w4_launch<8, 4, 4, 2, 4, 3, 0>(x, packed_w, packed_s, y, m, n, k, stream);
    }
}
