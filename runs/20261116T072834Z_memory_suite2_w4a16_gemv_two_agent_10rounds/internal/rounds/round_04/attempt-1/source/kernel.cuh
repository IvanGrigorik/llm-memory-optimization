// W4A16 GEMV, round 4. Keeps round 2's idea (8 output columns per warp, 32 lanes
// split k, weights decoded once per (column,word) and reused by all 4 x rows, x
// held in registers, warp-shuffle reduction) with two fixes:
//  * Uncoalesced access: lane l now owns weight WORD w = it*32 + l of each of its
//    8 columns, so the x uint4 a lane needs is exactly the uint4 lane l loads:
//    x reads become fully coalesced (16 sectors/req) instead of round 2's 4x
//    strided 32-sector pattern. Weight words are 4 B/lane => 128 B per warp
//    request (one full L2 line), still coalesced and still .cs streaming.
//  * Exposed load latency: the next tile's 8 weight words are prefetched before
//    the current tile is consumed (register double buffer, no shared memory),
//    and the block is 8 warps / 64 columns with __launch_bounds__(256,2) so 16
//    warps/SM hide the rest of the DRAM latency and each x byte is re-read by
//    half as many blocks. Tails are index-clamped and masked by a zero scale.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_CW    = 8;                    // output columns per warp
constexpr int W4_WARPS = 8;
constexpr int W4_BLOCK = W4_WARPS * 32;        // 256 threads
constexpr int W4_COLS  = W4_WARPS * W4_CW;     // 64 columns per block

// (nibble - 8) as float, no int->float conversion; exact for nibble in 0..15.
__device__ __forceinline__ float w4_nibf(unsigned int p, int q) {
    return __uint_as_float(0x4B000000u | ((p >> (4 * q)) & 15u)) - 8388616.0f;
}

__global__ void __launch_bounds__(W4_BLOCK, 2)
w4a16_gemv_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ qweight,
                  const __half* __restrict__ scales, float* __restrict__ y, int m, int n, int k) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int col0 = blockIdx.x * W4_COLS + warp * W4_CW;
    if (col0 >= n) return;                     // warp-uniform exit

    const int words   = k >> 3;                // uint32 words per column == uint4 of x per row
    const int sgroups = k >> 7;                // scales per column
    const int ntiles  = (words + 31) >> 5;     // tiles of 32 words (32 lanes x 8 nibbles)

    // Out-of-range columns are clamped to the last valid column: loads stay in
    // bounds and only the store is masked, so the inner loop stays branch free.
    int coff[W4_CW], soff[W4_CW];
    #pragma unroll
    for (int c = 0; c < W4_CW; ++c) {
        const int d = (c < n - col0) ? c : (n - 1 - col0);
        coff[c] = d * words;
        soff[c] = d * sgroups;
    }
    const unsigned int* __restrict__ wb = qweight + (std::size_t)col0 * words;
    const __half* __restrict__ sb = scales + (std::size_t)col0 * sgroups;
    const uint4* __restrict__ xq = reinterpret_cast<const uint4*>(x);
    const int xstride = words;

    for (int r0 = 0; r0 < m; r0 += 4) {
        const int nr = (m - r0) < 4 ? (m - r0) : 4;
        int xoff[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) xoff[r] = ((r < nr) ? (r0 + r) : (m - 1)) * xstride;

        float acc[4][W4_CW];
        #pragma unroll
        for (int r = 0; r < 4; ++r)
            #pragma unroll
            for (int c = 0; c < W4_CW; ++c) acc[r][c] = 0.0f;

        // prologue: weight words of tile 0
        unsigned int wv[W4_CW];
        const int wp = (lane < words) ? lane : (words - 1);
        #pragma unroll
        for (int c = 0; c < W4_CW; ++c) wv[c] = __ldcs(wb + coff[c] + wp);

        #pragma unroll 1
        for (int it = 0; it < ntiles; ++it) {
            // prefetch the next tile's weight words while the current tile computes
            const int itn = it + 1;
            const int wn  = itn * 32 + lane;
            const int wnc = (itn < ntiles) ? ((wn < words) ? wn : (words - 1)) : (words - 1);
            unsigned int wvn[W4_CW];
            #pragma unroll
            for (int c = 0; c < W4_CW; ++c) wvn[c] = __ldcs(wb + coff[c] + wnc);

            const int  w  = it * 32 + lane;
            const bool ok = (w < words);
            const int  wc = ok ? w : (words - 1);
            int gi = wc >> 4; if (gi > sgroups - 1) gi = sgroups - 1;

            uint4 xv[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) xv[r] = __ldg(xq + xoff[r] + wc);   // coalesced 512 B

            float sc[W4_CW];
            #pragma unroll
            for (int c = 0; c < W4_CW; ++c)
                sc[c] = ok ? __half2float(__ldg(sb + soff[c] + gi)) : 0.0f;  // zero => tail drops out

            float xf[4][8];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&xv[r].x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&xv[r].y));
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&xv[r].z));
                const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&xv[r].w));
                xf[r][0] = f0.x; xf[r][1] = f0.y;
                xf[r][2] = f1.x; xf[r][3] = f1.y;
                xf[r][4] = f2.x; xf[r][5] = f2.y;
                xf[r][6] = f3.x; xf[r][7] = f3.y;
            }

            #pragma unroll
            for (int c = 0; c < W4_CW; ++c) {
                const unsigned int p = wv[c];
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

            #pragma unroll
            for (int c = 0; c < W4_CW; ++c) wv[c] = wvn[c];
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
