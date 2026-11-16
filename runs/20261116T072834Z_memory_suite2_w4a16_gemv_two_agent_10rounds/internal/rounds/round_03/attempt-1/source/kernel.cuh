// W4A16 GEMV, round 3. Weights are staged through shared memory with a 5-stage
// cp.async pipeline (cp.async.cg, 16 B per thread, 512 B contiguous per warp), so
// memory-level parallelism no longer depends on registers/occupancy: 3 groups of
// 8 KB stay in flight per block. Lane l owns the weight words {it*128+q*32+l} of
// its 2 columns, so the x reads (one uint4 per row) are contiguous across the
// warp and the shared reads are conflict free (lanes walk consecutive words, a
// column is 128 words = 4 full bank rounds, so no padding is needed).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_TC     = 16;                    // output columns per block
constexpr int W4_CW     = 2;                     // columns per warp
constexpr int W4_WARPS  = 8;
constexpr int W4_BLOCK  = W4_WARPS * 32;         // 256 threads
constexpr int W4_U      = 32;                    // uint4 per column per stage
constexpr int W4_W      = W4_U * 4;              // 128 words = 1024 nibbles / stage
constexpr int W4_KT     = W4_W * 8;
constexpr int W4_STAGES = 5;
constexpr int W4_CP     = W4_TC * W4_U / W4_BLOCK;   // uint4 copied per thread

// (nibble - 8) as float, no int->float conversion; exact for nibble in 0..15.
__device__ __forceinline__ float w4_nibf(unsigned int p, int q) {
    return __uint_as_float(0x4B000000u | ((p >> (4 * q)) & 15u)) - 8388616.0f;
}
__device__ __forceinline__ void w4_cp16(void* dst, const void* src) {
    unsigned s = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(src));
}
__device__ __forceinline__ void w4_commit() { asm volatile("cp.async.commit_group;" ::); }
__device__ __forceinline__ void w4_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(W4_STAGES - 2));
}

__global__ void __launch_bounds__(W4_BLOCK, 2)
w4a16_gemv_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ qweight,
                  const __half* __restrict__ scales, float* __restrict__ y, int m, int n, int k) {
    __shared__ unsigned int smem[W4_STAGES][W4_TC][W4_W];

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int bcol = blockIdx.x * W4_TC;

    const int groups  = k >> 5;      // uint4 per column
    const int words   = k >> 3;      // uint32 words (== uint4 of x) per column
    const int sgroups = k >> 7;      // scales per column
    const int nk = (k + W4_KT - 1) / W4_KT;

    const uint4* __restrict__ wq = reinterpret_cast<const uint4*>(qweight);
    const uint4* __restrict__ xq = reinterpret_cast<const uint4*>(x);
    const int xstride = words;       // uint4 per x row

    const int cj  = threadIdx.x & 31;    // copy: uint4 index inside a stage
    const int cc0 = threadIdx.x >> 5;    // copy: first column of this thread

    const int cw0 = warp * W4_CW;
    const __half* sbase[W4_CW];
    #pragma unroll
    for (int c = 0; c < W4_CW; ++c) {
        int cc = bcol + cw0 + c; if (cc > n - 1) cc = n - 1;   // clamp: loads stay in bounds
        sbase[c] = scales + (std::size_t)cc * sgroups;
    }

    auto copy_stage = [&](int st, int ite) {
        const int base = ite * W4_U + cj;
        const int j = (base < groups) ? base : (groups - 1);   // tail clamped, masked by sc
        #pragma unroll
        for (int h = 0; h < W4_CP; ++h) {
            const int col = cc0 + h * (W4_BLOCK / 32);
            int gc = bcol + col; if (gc > n - 1) gc = n - 1;
            w4_cp16(&smem[st][col][cj * 4], wq + (std::size_t)gc * groups + j);
        }
    };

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

        #pragma unroll
        for (int s = 0; s < W4_STAGES - 1; ++s) {
            if (s < nk) copy_stage(s, s);
            w4_commit();
        }

        for (int it = 0; it < nk; ++it) {
            const int nx = it + W4_STAGES - 1;
            if (nx < nk) copy_stage(nx % W4_STAGES, nx);
            w4_commit();
            w4_wait();               // stage it (and it+1) arrived
            __syncthreads();
            const int st = it % W4_STAGES;

            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int w   = q * 32 + lane;              // word inside the stage tile
                const int xu  = it * W4_W + w;              // == uint4 index in the x row
                const bool ok = (xu < words);
                const int  xi = ok ? xu : (words - 1);
                int gi = it * 8 + q * 2 + (lane >> 4);
                if (gi > sgroups - 1) gi = sgroups - 1;
                float sc[W4_CW];
                #pragma unroll
                for (int c = 0; c < W4_CW; ++c)
                    sc[c] = ok ? __half2float(__ldg(sbase[c] + gi)) : 0.0f;   // zero => tail nibbles drop out

                float xf[4][8];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint4 xv = __ldg(xq + xoff[r] + xi);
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
                    const unsigned int p = smem[st][cw0 + c][w];
                    const float s = sc[c];
                    const float w0 = w4_nibf(p, 0) * s, w1 = w4_nibf(p, 1) * s;
                    const float w2 = w4_nibf(p, 2) * s, w3 = w4_nibf(p, 3) * s;
                    const float w4v = w4_nibf(p, 4) * s, w5 = w4_nibf(p, 5) * s;
                    const float w6 = w4_nibf(p, 6) * s, w7 = w4_nibf(p, 7) * s;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) {          // one decode, four rows
                        float t = acc[r][c];
                        t = fmaf(w0, xf[r][0], t);
                        t = fmaf(w1, xf[r][1], t);
                        t = fmaf(w2, xf[r][2], t);
                        t = fmaf(w3, xf[r][3], t);
                        t = fmaf(w4v, xf[r][4], t);
                        t = fmaf(w5, xf[r][5], t);
                        t = fmaf(w6, xf[r][6], t);
                        t = fmaf(w7, xf[r][7], t);
                        acc[r][c] = t;
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r >= nr) break;
            #pragma unroll
            for (int c = 0; c < W4_CW; ++c) {
                float s = acc[r][c];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) s += __shfl_down_sync(0xffffffffu, s, off);
                if (lane == 0 && cw0 + c + bcol < n)
                    y[(std::size_t)(r0 + r) * n + bcol + cw0 + c] = s;
            }
        }
    }
}

inline void launch_w4a16_gemv(const __half* x, const unsigned int* qweight, const __half* scales, float* y, int m,
                              int n, int k, cudaStream_t stream) {
    const int grid = (n + W4_TC - 1) / W4_TC;
    w4a16_gemv_kernel<<<grid, W4_BLOCK, 0, stream>>>(x, qweight, scales, y, m, n, k);
}
