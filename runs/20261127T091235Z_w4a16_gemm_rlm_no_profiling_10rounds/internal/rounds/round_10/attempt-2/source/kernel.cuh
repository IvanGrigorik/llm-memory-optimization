// W4A16 GEMM (y[m][n] = x[m][k] * W[n][k], 4-bit weights, one FP16 scale per 128 k).
//
// Round 10 rewrite of round 8: Unvectorized loads (primary), keeping the round-8 coalesced
// column mapping and scale-group walk.
//
// A 32-bit weight word holds two dequantized FP16 values at most, so packed_w keeps
// qweight's exact layout and size (k/8 uint32 per column, every access in bounds) and the
// hot loop peels nibbles - but each load is now a 16 B uint4 = four words = 32 weights of
// the thread's own column, which replaces 4 scalar loads per fetch and keeps the whole
// weight stream vectorized. Fetch f of a column covers weights 32f..32f+31 and its scale
// group is f>>2 (four fetches = 128 weights), so one scale load covers four fetches.
//
// hot kernel: lane l of warp w serves column col0 + 32*w + l, so a warp's 16 B weight loads
// form a contiguous 512 B run (coalesced). One x row chunk of 32 halves is the same address
// for all 512 threads of the block (broadcast, L1/L2 resident). BM rows x 512 columns per
// block, k split in CH fetches along z (z = 0 stores, the rest add), FP32 accumulation.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;   // weights per scale group along k
constexpr int KSTEP = 32;       // weights per 16 B weight fetch (4 words)

// ------------------------------------------------------------------ prepare (untimed)
// packed_w / packed_s keep the input layouts, so every buffer access below is in bounds.
inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    cudaMemcpyAsync(packed_w, qweight, static_cast<std::size_t>(n) * (k / 8) * sizeof(unsigned int),
                    cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(packed_s, scales, static_cast<std::size_t>(n) * (k / W4_GROUP) * sizeof(__half),
                    cudaMemcpyDeviceToDevice, stream);
}

// ------------------------------------------------------------------ hot kernel
// Each thread owns one output column; four FP32 accumulators absorb the four words of a
// fetch, so the 32 single-precision products of a fetch are folded in order per word.
template <int BM, int CH>
__global__ __launch_bounds__(512) void w4a16_gemm_kernel(const __half* __restrict__ x,
                                                         const unsigned int* __restrict__ packed_w,
                                                         const __half* __restrict__ scales, __half* __restrict__ y,
                                                         int n, int m, int kwords, int kgroups) {
    const int cols = gridDim.x;
    const int col0 = (blockIdx.x % cols) * 512;
    const int row0 = (blockIdx.x / cols) * BM;
    const int s0 = blockIdx.z * CH;                     // first 16 B fetch of this block
    const int sn = min(CH, kwords / 4 - s0);

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int mycol = col0 + wid * 32 + lane;
    const unsigned int* const wp = packed_w + static_cast<std::size_t>(mycol) * kwords;
    const __half* const sp = scales + static_cast<std::size_t>(mycol) * (k / W4_GROUP);
    const int gof = kwords * 8;

    float acc[BM][4];
#pragma unroll
    for (int i = 0; i < BM; ++i)
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) acc[i][kk] = 0.f;

    for (int s = 0; s < sn; ++s) {
        const int f = s0 + s;
        const uint4 wv = *reinterpret_cast<const uint4*>(wp + static_cast<std::size_t>(f) * 4);
        const float sc = __half2float(__ldg(sp + (f * KSTEP / W4_GROUP)));
        const int kb = f * KSTEP;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned int q = (j == 0) ? wv.x : (j == 1) ? wv.y : (j == 2) ? wv.z : wv.w;
#pragma unroll
            for (int i = 0; i < BM; ++i) {
                const int grow = row0 + i;
                if (grow >= m) break;
                const __half* const xr = x + static_cast<std::size_t>(grow) * gof + kb + j * 8;
                float t = 0.f;
#pragma unroll
                for (int b = 0; b < 8; ++b)
                    t += __half2float(__ldg(xr + b)) *
                         (static_cast<float>(static_cast<int>((q >> (4 * b)) & 15u) - 8) * sc);
                acc[i][j] += t;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < BM; ++i) {
        const int grow = row0 + i;
        if (grow >= m) break;
        const float v = acc[i][0] + acc[i][1] + acc[i][2] + acc[i][3];
        __half* const p = y + static_cast<std::size_t>(grow) * n + mycol;
        if (blockIdx.z == 0) *p = __float2half_rn(v);
        else *p = __hadd(*p, __float2half_rn(v));
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const int kwords = k / 8;
    const int kgroups = k / W4_GROUP;                   // scale groups per column
    const int nfetch = kwords / 4;                      // 16 B fetches per column
    const int bm = m <= 1 ? 1 : (m <= 16 ? 16 : 32);
    const int cb = m <= 1 ? 16 : 8;                     // rows per block
    const int cch = 16;                                 // fetches per k chunk (grid.z)
    const dim3 grid(static_cast<unsigned>((n / 512) * ((m + cb - 1) / cb)), 1,
                    static_cast<unsigned>((nfetch + cch - 1) / cch));
#define W4LAUNCH(BMM) \
    w4a16_gemm_kernel<BMM, 16><<<grid, 512, 0, stream>>>(x, packed_w, reinterpret_cast<const __half*>(packed_s), y, n, m, kwords, kgroups)
    if (bm == 1) W4LAUNCH(1);
    else if (bm == 16) W4LAUNCH(16);
    else W4LAUNCH(32);
#undef W4LAUNCH
}
