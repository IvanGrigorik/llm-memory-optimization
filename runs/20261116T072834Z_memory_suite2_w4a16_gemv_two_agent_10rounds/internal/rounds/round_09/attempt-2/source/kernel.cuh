// W4A16 GEMV, round 9 (built on round 5, the fastest round so far). Round 5's
// proven mapping is unchanged: 8 output columns per warp, 32 lanes split k, 16 B
// __ldcs uint4 weight loads walking contiguous words of one column, dequant
// decoded once per (column, word) and reused by all 4 x rows, x staged in a
// padded shared tile, warp-shuffle reduction, tails masked by a zero scale.
//  * Uncoalesced access: the global->shared x copy maps thread -> uint4 index as
//    tid + 256*t, so every warp copies 32 contiguous uint4 (512 B = 16 sectors,
//    all used) instead of round 5's stride-2 pattern that wasted half a sector.
//  * Exposed load latency: the x pipeline is 3 stages deep with ONE barrier per
//    k-tile (the stage refilled at tile it was consumed at it-1, which that
//    barrier already orders) and the next tile's 8 weight uint4 loads + scales
//    are issued before it, so their DRAM latency overlaps the x handoff and the
//    following tile's compute. No extra registers: the current tile's wv/sc are
//    dead at that point.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_CW    = 8;                    // output columns per warp
constexpr int W4_WARPS = 8;
constexpr int W4_BLOCK = W4_WARPS * 32;        // 256 threads
constexpr int W4_COLS  = W4_WARPS * W4_CW;     // 64 columns per block
constexpr int W4_TW    = 128;                  // weight words (== x uint4) per k-tile
constexpr int W4_TG    = W4_TW / 4;            // 32 uint4 groups per tile
constexpr int W4_TP    = 5;                    // padded uint4 slots per group (4 used)
constexpr int W4_ROWS  = 4;                    // x rows per pass
constexpr int W4_STG   = 3;                    // x tile stages (30 KB shared)

// (nibble - 8) as float, no int->float conversion; exact for nibble in 0..15.
__device__ __forceinline__ float w4_nibf(unsigned int p, int q) {
    return __uint_as_float(0x4B000000u | ((p >> (4 * q)) & 15u)) - 8388616.0f;
}

__device__ __forceinline__ void w4_cp16(void* dst, const void* src) {
    const unsigned int s = (unsigned int)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(src));
}
__device__ __forceinline__ void w4_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void w4_cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

// Coalesced fill of one x tile: 512 uint4 = 4 rows x 128 words, 2 per thread.
// Thread -> uint4 index is tid + 256*t, so each warp copies 512 contiguous bytes.
__device__ __forceinline__ void w4_fill_tile(uint4 (*sh)[W4_ROWS][W4_TG][W4_TP], int stage,
                                             const uint4* __restrict__ xq, const int* xoff,
                                             int ubase, int words) {
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int nn  = (int)threadIdx.x + t * W4_BLOCK;   // 0..511
        const int row = nn >> 7;                           // 128 uint4 per row tile
        const int rem = nn & 127;
        int w = ubase + rem;
        if (w >= words) w = words - 1;                     // tail clamp (scale is zeroed)
        w4_cp16(&sh[stage][row][rem >> 2][rem & 3], xq + xoff[row] + w);
    }
}

// This lane's 8 weight words (4 per column) plus their scales for one k-tile.
__device__ __forceinline__ void w4_load_w(int it, int lane, const unsigned int* __restrict__ wb,
                                          const int* coff, const __half* __restrict__ sb,
                                          const int* soff, int words, int sgroups,
                                          uint4* wv, float* sc) {
    const int  w0 = it * W4_TW + 4 * lane;     // this lane's first word of a column
    const bool ok = (w0 < words);
    const int  wc = ok ? w0 : (words - 4);
    int gi = w0 >> 4; if (gi > sgroups - 1) gi = sgroups - 1;
    #pragma unroll
    for (int c = 0; c < W4_CW; ++c) {
        wv[c] = __ldcs(reinterpret_cast<const uint4*>(wb + coff[c]) + (wc >> 2));
        sc[c] = ok ? __half2float(__ldg(sb + soff[c] + gi)) : 0.0f;  // zero => tail drops out
    }
}

__global__ void __launch_bounds__(W4_BLOCK, 2)
w4a16_gemv_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ qweight,
                  const __half* __restrict__ scales, float* __restrict__ y, int m, int n, int k) {
    __shared__ uint4 shx[W4_STG][W4_ROWS][W4_TG][W4_TP];   // 30 KB, 3 stages, padded

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int col0 = blockIdx.x * W4_COLS + warp * W4_CW;
    // Never return early: every warp of the block joins the __syncthreads().
    const int cbase = (col0 < n) ? col0 : (n - 1);

    const int words   = k >> 3;                  // uint32 words per column == uint4 of x
    const int sgroups = k >> 7;                  // scales per column
    const int ntiles  = (words + W4_TW - 1) / W4_TW;

    // Out-of-range columns are clamped to the last valid column; only the store
    // is masked, so the inner loop stays branch free.
    int coff[W4_CW], soff[W4_CW];
    #pragma unroll
    for (int c = 0; c < W4_CW; ++c) {
        const int d = (c < n - cbase) ? c : (n - 1 - cbase);
        coff[c] = d * words;
        soff[c] = d * sgroups;
    }
    const unsigned int* __restrict__ wb = qweight + (std::size_t)cbase * words;
    const __half* __restrict__ sb = scales + (std::size_t)cbase * sgroups;
    const uint4* __restrict__ xq = reinterpret_cast<const uint4*>(x);
    const int xstride = words;

    for (int r0 = 0; r0 < m; r0 += 4) {
        const int nr = (m - r0) < 4 ? (m - r0) : 4;
        int xoff[W4_ROWS];
        #pragma unroll
        for (int r = 0; r < W4_ROWS; ++r) xoff[r] = ((r < nr) ? (r0 + r) : (m - 1)) * xstride;

        float acc[4][W4_CW];
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int c = 0; c < W4_CW; ++c) acc[r][c] = 0.0f;

        uint4 wv[W4_CW];
        float sc[W4_CW];
        w4_load_w(0, lane, wb, coff, sb, soff, words, sgroups, wv, sc);

        // Prologue: 2 x tiles in flight; empty groups keep the group count aligned.
        w4_fill_tile(shx, 0, xq, xoff, 0, words);
        w4_cp_commit();
        if (ntiles > 1) w4_fill_tile(shx, 1, xq, xoff, W4_TW, words);
        w4_cp_commit();
        w4_cp_wait<1>();
        __syncthreads();

        int st = 0;                                  // stage holding tile `it`
        #pragma unroll 1
        for (int it = 0; it < ntiles; ++it) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float xf[W4_ROWS][8];
                #pragma unroll
                for (int r = 0; r < W4_ROWS; ++r) {
                    const uint4 xv = shx[st][r][lane][j];   // conflict free 128-bit shared read
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
                    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
                    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
                    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
                    xf[r][0] = f0.x; xf[r][1] = f0.y;
                    xf[r][2] = f1.x; xf[r][3] = f1.y;
                    xf[r][4] = f2.x; xf[r][5] = f2.y;
                    xf[r][6] = f3.x; xf[r][7] = f3.y;
                }
                #pragma unroll
                for (int c = 0; c < W4_CW; ++c) {
                    const unsigned int p = (j == 0) ? wv[c].x : (j == 1) ? wv[c].y
                                        : (j == 2) ? wv[c].z : wv[c].w;
                    const float s = sc[c];
                    const float q0 = w4_nibf(p, 0) * s, q1 = w4_nibf(p, 1) * s;
                    const float q2 = w4_nibf(p, 2) * s, q3 = w4_nibf(p, 3) * s;
                    const float q4 = w4_nibf(p, 4) * s, q5 = w4_nibf(p, 5) * s;
                    const float q6 = w4_nibf(p, 6) * s, q7 = w4_nibf(p, 7) * s;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {          // one decode, four rows
                        float t = acc[r][c];
                        t = fmaf(q0, xf[r][0], t);
                        t = fmaf(q1, xf[r][1], t);
                        t = fmaf(q2, xf[r][2], t);
                        t = fmaf(q3, xf[r][3], t);
                        t = fmaf(q4, xf[r][4], t);
                        t = fmaf(q5, xf[r][5], t);
                        t = fmaf(q6, xf[r][6], t);
                        t = fmaf(q7, xf[r][7], t);
                        acc[r][c] = t;
                    }
                }
            }
            // Issue the next tile's weight + scale loads before the handoff so their
            // DRAM latency overlaps the barrier and the next tile's compute.
            if (it + 1 < ntiles) w4_load_w(it + 1, lane, wb, coff, sb, soff, words, sgroups, wv, sc);
            // Refill the stage consumed one tile ago (ordered by the previous barrier).
            int stf = st + 2; if (stf >= W4_STG) stf -= W4_STG;
            if (it + 2 < ntiles) w4_fill_tile(shx, stf, xq, xoff, (it + 2) * W4_TW, words);
            w4_cp_commit();
            w4_cp_wait<1>();     // tile `it+1` has landed
            __syncthreads();     // one barrier per k-tile
            st = (st + 1 == W4_STG) ? 0 : st + 1;
        }

        w4_cp_wait<0>();   // drain the leftover stages
        __syncthreads();   // all warps are done with every stage before the next pass

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r >= nr) break;
            #pragma unroll
            for (int c = 0; c < W4_CW; ++c) {
                float s = acc[r][c];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
                if (lane == 0 && col0 + c < n)
                    y[(std::size_t)(r0 + r) * n + col0 + c] = s;
            }
        }
    }
}

inline void launch_w4a16_gemv(const __half* x, const unsigned int* qweight, const __half* scales, float* y, int m,
                              int n, int k, cudaStream_t stream) {
    const int grid = (n + W4_COLS - 1) / W4_COLS;
    w4a16_gemv_kernel<<<grid, W4_BLOCK, 0, stream>>>(x, qweight, scales, y, m, n, k);
}
