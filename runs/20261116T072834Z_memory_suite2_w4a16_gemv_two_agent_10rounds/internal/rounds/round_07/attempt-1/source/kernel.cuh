// W4A16 GEMV, round 7 (built on round 5). Same weight path as round 5 (warp
// owns 8 columns, 16 B ld.global.cs uint4 loads of one column's words, dequant
// decoded once per (column,word) and reused by all 4 x rows, x staged per k-tile
// in padded shared memory, warp-shuffle reduction, zero-scale tail masking).
// Two changes:
//  * Exposed load latency: the weight tile is split into two half-tiles (4
//    columns each) that are software pipelined in registers - the next half's 4
//    uint4 loads (explicit ld.global.cs so they cannot be sunk) are issued while
//    the previous half computes, and tile t+1's half A is issued during tile t,
//    so no warp ever waits on a weight load it is about to use. Same register
//    budget as round 5's 8-wide buffer.
//  * Uncoalesced access: the global->shared x copy maps thread -> uint4 index
//    tid + 256*t so each warp copies 32 consecutive uint4 (512 B, all sectors
//    used) instead of round 5's stride-2 pattern.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_CW    = 8;                    // output columns per warp
constexpr int W4_HW    = W4_CW / 2;            // columns per half tile
constexpr int W4_WARPS = 8;
constexpr int W4_BLOCK = W4_WARPS * 32;        // 256 threads
constexpr int W4_COLS  = W4_WARPS * W4_CW;     // 64 columns per block
constexpr int W4_TW    = 128;                  // weight words (== x uint4) per k-tile
constexpr int W4_TG    = W4_TW / 4;            // 32 uint4 groups per tile
constexpr int W4_TP    = 5;                    // padded uint4 slots per group (4 used)
constexpr int W4_ROWS  = 4;                    // x rows per pass

// (nibble - 8) as float, no int->float conversion; exact for nibble in 0..15.
__device__ __forceinline__ float w4_nibf(unsigned int p, int q) {
    return __uint_as_float(0x4B000000u | ((p >> (4 * q)) & 15u)) - 8388616.0f;
}

// streaming 16 B weight load; volatile so it is issued where written (prefetch).
__device__ __forceinline__ uint4 w4_ldcs16(const void* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void w4_cp16(void* dst, const void* src) {
    const unsigned int s = (unsigned int)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(src));
}
__device__ __forceinline__ void w4_cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void w4_cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }

// Coalesced fill of one x tile: 512 uint4 = 4 rows x 128 words, 2 per thread.
// thread -> uint4 index is tid + 256*t, so a warp copies 512 contiguous bytes.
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

// Issue the 4 column loads of one half tile (prefetch: used one step later).
__device__ __forceinline__ void w4_load_half(uint4 (&wv)[W4_HW], float (&sc)[W4_HW],
                                             const unsigned int* __restrict__ wb, const int* coff,
                                             const __half* __restrict__ sb, const int* soff,
                                             int cb, int wc, bool ok, int gi) {
    #pragma unroll
    for (int c = 0; c < W4_HW; ++c) {
        wv[c] = w4_ldcs16(reinterpret_cast<const uint4*>(wb + coff[cb + c]) + (wc >> 2));
        sc[c] = ok ? __half2float(__ldg(sb + soff[cb + c] + gi)) : 0.0f;  // zero => tail drops out
    }
}

// Accumulate 4 columns (cb .. cb+3) of one k-tile: decode once, use for 4 rows.
__device__ __forceinline__ void w4_half(const uint4 (&wv)[W4_HW], const float (&sc)[W4_HW],
                                        const uint4 (*sh)[W4_ROWS][W4_TG][W4_TP], int st, int lane,
                                        float (&acc)[W4_ROWS][W4_CW], int cb) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float xf[W4_ROWS][8];
        #pragma unroll
        for (int r = 0; r < W4_ROWS; ++r) {
            const uint4 xv = sh[st][r][lane][j];   // conflict free 128-bit shared read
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
        for (int c = 0; c < W4_HW; ++c) {
            const unsigned int p = (j == 0) ? wv[c].x : (j == 1) ? wv[c].y
                                : (j == 2) ? wv[c].z : wv[c].w;
            const float s = sc[c];
            const float q0 = w4_nibf(p, 0) * s, q1 = w4_nibf(p, 1) * s;
            const float q2 = w4_nibf(p, 2) * s, q3 = w4_nibf(p, 3) * s;
            const float q4 = w4_nibf(p, 4) * s, q5 = w4_nibf(p, 5) * s;
            const float q6 = w4_nibf(p, 6) * s, q7 = w4_nibf(p, 7) * s;
            #pragma unroll
            for (int r = 0; r < W4_ROWS; ++r) {          // one decode, four rows
                float t = acc[r][cb + c];
                t = fmaf(q0, xf[r][0], t);
                t = fmaf(q1, xf[r][1], t);
                t = fmaf(q2, xf[r][2], t);
                t = fmaf(q3, xf[r][3], t);
                t = fmaf(q4, xf[r][4], t);
                t = fmaf(q5, xf[r][5], t);
                t = fmaf(q6, xf[r][6], t);
                t = fmaf(q7, xf[r][7], t);
                acc[r][cb + c] = t;
            }
        }
    }
}

__global__ void __launch_bounds__(W4_BLOCK, 2)
w4a16_gemv_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ qweight,
                  const __half* __restrict__ scales, float* __restrict__ y, int m, int n, int k) {
    __shared__ uint4 shx[2][W4_ROWS][W4_TG][W4_TP];   // 20 KB, 2 stages, padded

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

        w4_fill_tile(shx, 0, xq, xoff, 0, words);
        w4_cp_commit();

        // weight prologue: half A (columns 0..3) of tile 0 in flight
        int  w0 = 4 * lane;
        bool ok = (w0 < words);
        int  wc = ok ? w0 : (words - 4);
        int  gi = w0 >> 4; if (gi > sgroups - 1) gi = sgroups - 1;
        uint4 wvA[W4_HW]; float scA[W4_HW];
        w4_load_half(wvA, scA, wb, coff, sb, soff, 0, wc, ok, gi);

        #pragma unroll 1
        for (int it = 0; it < ntiles; ++it) {
            // prefetch the next x tile into the other stage while this one is used
            if (it + 1 < ntiles) {
                w4_fill_tile(shx, (it + 1) & 1, xq, xoff, (it + 1) * W4_TW, words);
                w4_cp_commit();
                w4_cp_wait<1>();
            } else {
                w4_cp_wait<0>();
            }
            __syncthreads();

            const int st = it & 1;

            // half B of this tile is issued, then half A computes under it
            uint4 wvB[W4_HW]; float scB[W4_HW];
            w4_load_half(wvB, scB, wb, coff, sb, soff, W4_HW, wc, ok, gi);
            w4_half(wvA, scA, shx, st, lane, acc, 0);

            // half A of tile it+1 issued, then half B of this tile computes
            const int  w0n = (it + 1) * W4_TW + 4 * lane;
            const bool okn = (w0n < words);
            const int  wcn = okn ? w0n : (words - 4);
            int gin = w0n >> 4; if (gin > sgroups - 1) gin = sgroups - 1;
            w4_load_half(wvA, scA, wb, coff, sb, soff, 0, wcn, okn, gin);
            w4_half(wvB, scB, shx, st, lane, acc, W4_HW);

            wc = wcn; ok = okn; gi = gin;
            __syncthreads();   // stage is free for the prefetch two tiles ahead
        }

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
