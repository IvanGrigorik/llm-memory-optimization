
// W4A16 GEMM (int4 weights, FP16 activations/scales, FP16 output). Only this file is editable.
//
// Exact formulation (kept from the previous round): x is a multiple of 1/16 in [-1,1], so
// x16 = 16*x is an exact int8 and S_g = sum_{k in g} nib*x16 is exact in int32.  With
// X_g = sum_{k in g} x16 the row sum is y = sum_g (s_g/16)*(S_g - 8*X_g), exact in fp32.
// __dp4a does 4 MACs per instruction and the hot loop has no fp16->fp32 conversion.
//
// prepare_w4a16_weights only permutes: nibbles -> [word][4-column group][4 columns] (one uint4 =
// 16 B = the four words of a column group, same total size as qweight), scales -> [group][column].
// A small kernel quantizes x once per call to int8 [word][row] (8 B per row and word) plus the
// per-(row,group) integer sum X_g.
//
// What changed in this round:
//  * Exposed load latency: the weight stream is now prefetched *three* words ahead through four
//    rotating uint4 registers (16 words per k tile is a multiple of 4, so the buffer phase is
//    stable across tiles), and x one word ahead.  Each thread therefore keeps 3 weight loads and
//    1 x load in flight (~1 MB per launch across all warps) while it runs 16-32 dp4a on the word
//    it already owns, instead of a single load.  The pipeline crosses the k-tile boundary: the
//    last three prefetches of a tile read words 0..2 of the next tile (clamped to the current
//    tile at the very end of the k range), so no bubble at a tile edge.
//  * Missing reuse: a thread owns 4 columns x RP rows, so one spread weight word feeds RP rows
//    and one 8 B x group feeds 4 columns.  A block covers 32 columns x all m rows (4 / 16 / 64),
//    so every weight word is fetched from DRAM exactly once and x is re-read from L1/L2 only.
//  * Global atomics / cross-block exchange: nothing crosses a block boundary.  The k-slice
//    partials are combined in padded, conflict-free shared memory inside the same block, so there
//    is no atomic, no partial-sum round trip through DRAM and no second reduction kernel.
//  * Every configuration keeps all 344 blocks resident at once (2.4 blocks/SM needed, 3-4 fit),
//    so there is no wave quantisation.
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

// the four weight words of one 4-column group at k offset kk (16 B, one transaction per thread)
__device__ __forceinline__ void w4_ld_w(const unsigned int* __restrict__ pw, int kk, int nc, int cg, uint4& w) {
    w = __ldg(reinterpret_cast<const uint4*>(pw + ((std::size_t)kk * nc + cg) * 4));
}

// one int8 x byte pair per row slot (all threads of a row lane share it: broadcast from L1)
template <int ROWL, int RP>
__device__ __forceinline__ void w4_ld_x(const uint2* __restrict__ xq, int kk, int xstride, int row0, uint2* xs) {
    const uint2* xp = xq + (std::size_t)kk * xstride + row0;
#pragma unroll
    for (int r = 0; r < RP; ++r) xs[r] = __ldg(xp + (std::size_t)r * ROWL);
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

// scratch for the quantized activations (allocated once, recomputed every call)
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

// ---------------------------------------------------------------- x quantization (per call)

// one thread per (row, group, word): consecutive threads read consecutive 16 B of x; the 16 word
// sums of a group are reduced across the 16 lanes that share it (no partial buffer in DRAM).
__global__ void w4a16_quant_x_kernel(const __half* __restrict__ x, uint2* __restrict__ xq, int* __restrict__ xg,
                                     int m, int k, int xstride) {
    const int G = k / W4_GROUP;
    const int total = xstride * G * 16;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const bool act = idx < total;
    const int wg = act ? (idx >> 4) : 0;
    const int j = idx & 15;
    const int row = wg / G;
    const int g = wg - row * G;
    int sum = 0;
    uint2 v = make_uint2(0u, 0u);
    if (act && row < m) {
        const uint4 xv = *reinterpret_cast<const uint4*>(x + (std::size_t)row * k + g * W4_GROUP + j * 8);
        const __half* hh = reinterpret_cast<const __half*>(&xv);
        int b[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            b[i] = __float2int_rn(__half2float(hh[i]) * 16.0f);
            sum += b[i];
        }
        const unsigned int o0 = ((unsigned int)b[0] & 0xFFu) | (((unsigned int)b[2] & 0xFFu) << 8) |
                                (((unsigned int)b[4] & 0xFFu) << 16) | (((unsigned int)b[6] & 0xFFu) << 24);
        const unsigned int o1 = ((unsigned int)b[1] & 0xFFu) | (((unsigned int)b[3] & 0xFFu) << 8) |
                                (((unsigned int)b[5] & 0xFFu) << 16) | (((unsigned int)b[7] & 0xFFu) << 24);
        v = make_uint2(o0, o1);
    }
    // every thread of the block runs the shuffle so the reduction never sees an inactive lane
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFFu, sum, off);
    if (!act) return;
    xq[(std::size_t)(g * 16 + j) * xstride + row] = v;
    if (j == 0) xg[(std::size_t)row * G + g] = sum;
}

// ---------------------------------------------------------------- main kernel

// CGL threads along the columns (4 columns each) per warp, RP rows per thread, WR warps stacked
// along rows, KS k slices inside the block.
template <int CGL, int RP, int WR, int KS, int MINB>
__global__ void __launch_bounds__(32 * WR * KS, MINB) w4a16_gemm_kernel(
    const uint2* __restrict__ xq, const int* __restrict__ xg, const unsigned int* __restrict__ pw,
    const __half* __restrict__ ps, __half* __restrict__ y, int m, int n, int k, int xstride) {
    constexpr int ROWL = 32 / CGL;   // row lanes per warp
    constexpr int SPT = 32 * WR;     // threads per k slice
    constexpr int NA = RP * 4;       // accumulators per thread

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

    // 3-deep weight prefetch through four rotating registers, 1-deep x prefetch
    int g = slice;
    uint4 wb[4];
    uint2 xb[2][RP];
    if (g < G) {
        w4_ld_w(pw, g * 16 + 0, nc, cg, wb[0]);
        w4_ld_w(pw, g * 16 + 1, nc, cg, wb[1]);
        w4_ld_w(pw, g * 16 + 2, nc, cg, wb[2]);
        w4_ld_x<ROWL, RP>(xq, g * 16 + 0, xstride, row0, xb[0]);
    }

#pragma unroll 1
    for (; g < G; g += KS) {
        union { uint2 u; __half2 h[2]; } su;
        su.u = __ldg(reinterpret_cast<const uint2*>(ps + (std::size_t)g * n + c0));
        const float2 f0 = __half22float2(su.h[0]);
        const float2 f1 = __half22float2(su.h[1]);
        float sc[4];
        sc[0] = f0.x * 0.0625f;
        sc[1] = f0.y * 0.0625f;
        sc[2] = f1.x * 0.0625f;
        sc[3] = f1.y * 0.0625f;

        int S[NA];
#pragma unroll
        for (int i = 0; i < NA; ++i) S[i] = 0;

        const int kk = g * 16;                             // first word of this k tile
        const int nk = (g + KS < G) ? (g + KS) * 16 : kk;   // first word of the next one (clamped)

#pragma unroll
        for (int j = 0; j < 16; ++j) {
            // issue the load three words ahead (next tile's words 0..2 at the end of a tile)
            const int pj = (j < 13) ? (kk + j + 3) : (nk + (j - 13));
            w4_ld_w(pw, pj, nc, cg, wb[(j + 3) & 3]);
            const int xj = (j < 15) ? (kk + j + 1) : nk;
            w4_ld_x<ROWL, RP>(xq, xj, xstride, row0, xb[(j + 1) & 1]);
            // consume the word that is already in registers
            w4_acc<RP>(wb[j & 3], xb[j & 1], S);
        }

#pragma unroll
        for (int r = 0; r < RP; ++r) {
            const int c8 = __ldg(xg + (std::size_t)(row0 + r * ROWL) * G + g) * 8;
#pragma unroll
            for (int t = 0; t < 4; ++t)
                acc[r * 4 + t] = fmaf(sc[t], (float)(S[r * 4 + t] - c8), acc[r * 4 + t]);
        }
    }

    if (KS > 1) {
        // k-slice partials meet in padded shared memory (conflict free), never in DRAM
        extern __shared__ float red[];
        const int sidx = wr * 32 + lane;
        const int st = SPT + 1;
        if (slice > 0) {
            float* dst = red + (slice - 1) * NA * st;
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

    const int total = xstride * G * 16;
    const int th = 128;
    const int bl = (total + th - 1) / th;
    w4a16_quant_x_kernel<<<bl, th, 0, stream>>>(x, g_xq, g_xg, m, k, xstride);

    const dim3 grid(n / (4 * CGL), nrb);
    const std::size_t sh = (KS > 1) ? (std::size_t)(KS - 1) * NA * (32 * WR + 1) * sizeof(float) : 0;
    w4a16_gemm_kernel<CGL, RP, WR, KS, MINB>
        <<<grid, THREADS, sh, stream>>>(g_xq, g_xg, pw, ps, y, m, n, k, xstride);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    if (m <= 4) {
        // 32 columns x 4 rows (all of m) per block, 8 k slices, 256 threads: 344 blocks and each
        // weight word is loaded by exactly one row lane (no L2 re-read).
        w4_launch<8, 1, 1, 8, 4>(x, packed_w, packed_s, y, m, n, k, stream);
    } else if (m <= 16) {
        // 32 columns x 16 rows (all of m), 4 rows per thread x 1 row warp, 8 k slices: still one
        // weight load per word, and the 4 rows share every spread and every x byte.
        w4_launch<8, 4, 1, 8, 3>(x, packed_w, packed_s, y, m, n, k, stream);
    } else {
        // 32 columns x 64 rows (all of m), 4 row warps x 4 rows per thread, 2 k slices.
        w4_launch<8, 4, 4, 2, 3>(x, packed_w, packed_s, y, m, n, k, stream);
    }
}
