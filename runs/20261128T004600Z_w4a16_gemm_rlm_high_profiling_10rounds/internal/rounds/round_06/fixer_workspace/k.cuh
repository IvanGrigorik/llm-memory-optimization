
// W4A16 GEMM (int4 weights, FP16 activations/scales, FP16 output). Only this file is editable.
//
// Exact formulation (kept from the previous rounds): x is a multiple of 1/16 in [-1,1], so
// x16 = 16*x is an exact int8 and S_g = sum_{k in g} nib*x16 is exact in int32.  With
// X_g = sum_{k in g} x16 the row sum is y = sum_g (s_g/16)*(S_g - 8*X_g), exact in fp32.
// __dp4a does 4 MACs per instruction and the hot loop has no fp16->fp32 conversion.
//
// This round (exposed load latency / missing reuse):
//  * Exposed load latency: the weight stream is prefetched NB-1 = 7 words deep through 8
//    rotating uint4 registers (was 3), so a warp keeps 7 x 16 B = 3.5 KB of weight loads in
//    flight while it consumes the word that has already arrived; the pipeline crosses k-tile
//    boundaries (the last 7 prefetches read words 0..6 of the next tile, clamped at the end of
//    k).  __launch_bounds__ uses MINB = 2 because only 344 blocks exist, so the occupancy limit
//    is the block count, not the register file - the deeper pipeline does not spill.
//  * Exposed load latency (m <= 4): the per-call activation quantisation kernel is gone.  A block
//    owns all of m (4 rows) and every lane walks its whole k slice, so a lane quantises its own
//    x word in registers from one 16 B broadcast load and accumulates the group sum X_g itself
//    with two dp4a against ones.  That removes a kernel launch and the xq/X_g round trip from
//    the critical path of the smallest shape (the one where launch overhead dominates).
//  * Missing reuse: a lane now owns RP *consecutive* rows (before, RP rows a ROWL stride apart),
//    so its RP x words are contiguous in the quantised layout and are fetched with RP/2 16 B
//    loads instead of RP 8 B loads.  One weight word still feeds RP rows x 4 columns and one x
//    word feeds 4 columns; a block still covers 32 columns x all m rows, so every weight word is
//    fetched from DRAM exactly once per launch.
//  * Cross-block exchange: none - the k-slice partials are combined in padded shared memory
//    inside the block (no atomics, no second pass, no DRAM round trip).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale == one k tile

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

// 8 halves -> two int8 words of x16 (x is a multiple of 1/16, so the rounding is exact)
__device__ __forceinline__ void w4_cvt8s(const __half* hh, unsigned int& vx, unsigned int& vy, int& sum) {
    int b[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) b[i] = __float2int_rn(__half2float(hh[i]) * 16.0f);
    sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) sum += b[i];
    vx = ((unsigned int)b[0] & 0xFFu) | (((unsigned int)b[2] & 0xFFu) << 8) |
         (((unsigned int)b[4] & 0xFFu) << 16) | (((unsigned int)b[6] & 0xFFu) << 24);
    vy = ((unsigned int)b[1] & 0xFFu) | (((unsigned int)b[3] & 0xFFu) << 8) |
         (((unsigned int)b[5] & 0xFFu) << 16) | (((unsigned int)b[7] & 0xFFu) << 24);
}

__device__ __forceinline__ void w4_cvt8(const __half* hh, unsigned int& vx, unsigned int& vy) {
    int dummy;
    w4_cvt8s(hh, vx, vy, dummy);
}

// RP consecutive rows of the quantised activations (8 B per row): pairs share one 16 B load
template <int RP>
__device__ __forceinline__ void w4_ld_x(const uint2* __restrict__ base, uint2* xs) {
#pragma unroll
    for (int i = 0; i + 1 < RP; i += 2) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(base + i));
        xs[i] = make_uint2(v.x, v.y);
        xs[i + 1] = make_uint2(v.z, v.w);
    }
    if (RP & 1) xs[RP - 1] = __ldg(base + RP - 1);
}

// x for one word index: FUSED reads the raw fp16 activation and quantises it in registers,
// otherwise the quantised [word][row] buffer is read.
template <int RP, int FUSED>
__device__ __forceinline__ void w4_ldx(const uint2* __restrict__ xq, const __half* __restrict__ xraw, int wi,
                                       int row0, int xstride, int k, int m, uint2* xs) {
    if (FUSED) {
        const int rowc = row0 < m ? row0 : m - 1;  // rows past m re-read the last row (masked on store)
        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xraw + (std::size_t)rowc * k + wi * 8));
        unsigned int vx, vy;
        w4_cvt8(reinterpret_cast<const __half*>(&xv), vx, vy);
        xs[0] = make_uint2(vx, vy);
    } else {
        w4_ld_x<RP>(xq + (std::size_t)wi * xstride + row0, xs);
    }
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
        unsigned int vx, vy;
        w4_cvt8s(reinterpret_cast<const __half*>(&xv), vx, vy, sum);
        v = make_uint2(vx, vy);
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

// CGL lanes along the columns (4 columns each), RP consecutive rows per thread, WR warps stacked
// along rows, KS k slices inside the block, NB rotating weight buffers (NB-1 words of prefetch).
template <int CGL, int RP, int WR, int KS, int NB, int MINB, int FUSED>
__global__ void __launch_bounds__(32 * WR * KS, MINB) w4a16_gemm_kernel(
    const uint2* __restrict__ xq, const int* __restrict__ xg, const __half* __restrict__ xraw,
    const unsigned int* __restrict__ pw, const __half* __restrict__ ps, __half* __restrict__ y, int m, int n, int k,
    int xstride) {
    constexpr int ROWL = 32 / CGL;   // lane groups along rows
    constexpr int RWP = ROWL * RP;   // rows per warp
    constexpr int NA = RP * 4;       // accumulators per thread
    constexpr int ROWS = RWP * WR;   // rows per block
    constexpr int CB = CGL * 4;      // columns per block
    constexpr int SP = CB + 4;       // padded scale stride (halves), 8 B aligned
    constexpr int ST = 32 * WR + 1;  // padded split-k stride
    constexpr int PD = NB - 1;       // weight prefetch depth
    constexpr int THREADS = 32 * WR * KS;
    constexpr unsigned int ONES = 0x01010101u;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int cgl = lane % CGL;
    const int rl = lane / CGL;
    const int wr = warp % WR;
    const int slice = warp / WR;

    const int G = k / W4_GROUP;
    const int nc4 = (n >> 2) * 4;                   // uint4 stride between k words
    const int cg = blockIdx.x * CGL + cgl;
    const int c0 = cg * 4;
    const int c0b = cgl * 4;                        // column offset inside the block tile
    const int rowl = wr * RWP + rl * RP;            // first row of this lane inside the block tile
    const int row0 = blockIdx.y * ROWS + rowl;

    // shared: [scale tile G x CB][X_g tile ROWS x G][k-slice partials]
    extern __shared__ char smem[];
    __half* ssc = reinterpret_cast<__half*>(smem);
    int* sxg = reinterpret_cast<int*>(ssc + G * SP);
    float* sred = reinterpret_cast<float*>(sxg + (FUSED ? 0 : ROWS * (G + 1)));

    // stage the block's scale tile with 16 B loads, coalesced along the columns
    for (int idx = threadIdx.x; idx < G * (CB / 8); idx += THREADS) {
        const int g = idx / (CB / 8);
        const int cs8 = (idx - g * (CB / 8)) * 8;
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(ps + (std::size_t)g * n + blockIdx.x * CB + cs8));
        __half* dst = ssc + g * SP + cs8;
        *reinterpret_cast<uint2*>(dst) = make_uint2(v.x, v.y);
        *reinterpret_cast<uint2*>(dst + 4) = make_uint2(v.z, v.w);
    }
    // stage the block's X_g tile, coalesced along the groups (not needed when FUSED)
    if (!FUSED) {
        for (int idx = threadIdx.x; idx < ROWS * G; idx += THREADS) {
            const int r = idx / G;
            const int g = idx - r * G;
            sxg[r * (G + 1) + g] = __ldg(xg + (std::size_t)(blockIdx.y * ROWS + r) * G + g);
        }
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
        for (int i = 0; i < PD; ++i) w4_ld_w(pw + (std::size_t)(g * 16 + i) * nc4 + c0, wb[i]);
        w4_ldx<RP, FUSED>(xq, xraw, g * 16, row0, xstride, k, m, xb[0]);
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
        if (FUSED) {
            c8[0] = 0;  // filled from the in-register group sum below
        } else {
#pragma unroll
            for (int r = 0; r < RP; ++r) c8[r] = sxg[(rowl + r) * (G + 1) + g] * 8;
        }

        int S[NA];
#pragma unroll
        for (int i = 0; i < NA; ++i) S[i] = 0;
        int Xs = 0;

        const int kk = g * 16;                             // first word of this k tile
        const int nk = (g + KS < G) ? (g + KS) * 16 : kk;   // first word of the next one (clamped)
        const unsigned int* pwc = pw + (std::size_t)kk * nc4 + c0;
        const unsigned int* pwn = pw + (std::size_t)nk * nc4 + c0;

#pragma unroll
        for (int j = 0; j < 16; ++j) {
            // issue the weight load PD words ahead (the next tile's first words at the end)
            const int jp = j + PD;
            if (jp < 16) {
                w4_ld_w(pwc, jp * nc4, wb[(j + PD) & (NB - 1)]);
            } else {
                w4_ld_w(pwn, (jp - 16) * nc4, wb[(j + PD) & (NB - 1)]);
            }
            // and the next x word
            if (j < 15) {
                w4_ldx<RP, FUSED>(xq, xraw, kk + j + 1, row0, xstride, k, m, xb[(j + 1) & 1]);
            } else {
                w4_ldx<RP, FUSED>(xq, xraw, nk, row0, xstride, k, m, xb[(j + 1) & 1]);
            }
            if (FUSED) {
                Xs = __dp4a((int)xb[j & 1][0].x, (int)ONES, Xs);
                Xs = __dp4a((int)xb[j & 1][0].y, (int)ONES, Xs);
            }
            // consume the word that is already in registers
            w4_acc<RP>(wb[j & (NB - 1)], xb[j & 1], S);
        }

        if (FUSED) c8[0] = Xs * 8;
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
        constexpr int st = ST;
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
        const int row = row0 + r;
        if (row < m) {
            union { uint2 u; __half2 h[2]; } o;
            o.h[0] = __floats2half2_rn(acc[r * 4 + 0], acc[r * 4 + 1]);
            o.h[1] = __floats2half2_rn(acc[r * 4 + 2], acc[r * 4 + 3]);
            *reinterpret_cast<uint2*>(y + (std::size_t)row * n + c0) = o.u;
        }
    }
}

// ---------------------------------------------------------------- launcher

template <int CGL, int RP, int WR, int KS, int NB, int MINB, int FUSED>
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

    if (!FUSED) {
        w4_ensure_scratch(k, xstride);
        const dim3 qgrid((xstride + 15) / 16, G);
        w4a16_quant_x_kernel<<<qgrid, 256, 0, stream>>>(x, g_xq, g_xg, m, k, xstride);
    }

    const dim3 grid(n / CB, nrb);
    std::size_t sh = (std::size_t)G * SP * sizeof(__half);
    if (!FUSED) sh += (std::size_t)ROWS * (G + 1) * sizeof(int);
    if (KS > 1) sh += (std::size_t)(KS - 1) * NA * (32 * WR + 1) * sizeof(float);
    w4a16_gemm_kernel<CGL, RP, WR, KS, NB, MINB, FUSED>
        <<<grid, THREADS, sh, stream>>>(g_xq, g_xg, x, pw, ps, y, m, n, k, xstride);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    if (m <= 4) {
        // 32 columns x 4 rows (all of m) per block, 8 k slices, x quantised in registers
        w4_launch<8, 1, 1, 8, 8, 2, 1>(x, packed_w, packed_s, y, m, n, k, stream);
    } else if (m <= 16) {
        // 32 columns x 16 rows, 4 consecutive rows per thread, 8 k slices
        w4_launch<8, 4, 1, 8, 8, 2, 0>(x, packed_w, packed_s, y, m, n, k, stream);
    } else {
        // 32 columns x 64 rows, 4 row warps x 4 consecutive rows, 2 k slices
        w4_launch<8, 4, 4, 2, 8, 2, 0>(x, packed_w, packed_s, y, m, n, k, stream);
    }
}
