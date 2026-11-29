// W4A16 GEMM (y[m][n] = x[m][k] * W[n][k], 4-bit weights, one FP16 scale per 128 k).
//
// Round 10 rewrite of round 8: Unvectorized loads (primary), keeping the round-8 coalesced
// column mapping and scale-group walk.
//
// A 32-bit weight word holds two dequantized FP16 values at most, so packed_w keeps
// qweight's exact layout and size (k/8 uint32 per column; every access is in bounds) and
// the hot loop peels nibbles - but each load is now a 16 B uint4 = four words = 32 weights
// of the thread's own column, replacing four scalar loads per fetch and keeping the whole
// weight stream vectorized. Fetch f of a column covers weights 32f..32f+31 and its scale
// group is f*32/128 = f>>2 (four fetches = 128 weights), so one scale load serves four
// fetches.
//
// hot kernel: 512 threads = 16 warps x 32 lanes, one output column per thread, so a warp's
// 16 B weight loads form a contiguous 512 B run (coalesced). The 32 halves of x for a fetch
// are the same address for every thread of the block (broadcast, L1/L2 resident), so they
// are fetched once and serve all 512 columns. Grid (ceil(n/512), ceil(m/BM)); each block
// walks the whole k range, so there is no split-k and y is written exactly once per element.
// Accumulation is exact FP32 in k order, rounded once to FP16 on store.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;   // weights per scale group along k
constexpr int KSTEP = 32;       // weights per 16 B weight fetch (4 words)

// ------------------------------------------------------------------ prepare (untimed)
// packed_w / packed_s keep the input layouts, so every index of the hot kernel is in bounds.
// The copy walks 16 B units with explicit vector types, so packed_w is used only through
// 16 B accesses (the driver guarantees __align__(16) for the buffers it allocates).
__global__ void w4a16_copy_kernel(const unsigned int* __restrict__ qweight, const __half* __restrict__ scales,
                                 unsigned int* __restrict__ packed_w, __half* __restrict__ packed_s, int n, int kwords,
                                 int kgroups) {
    const int col = blockIdx.y;
    const int f = blockIdx.z * blockDim.x + threadIdx.x;
    const int nf = kwords / 4;                        // 16 B weight units per column
    if (f < nf) {
        const uint4 v = *reinterpret_cast<const uint4*>(qweight + static_cast<std::size_t>(col) * kwords + f * 4);
        *reinterpret_cast<uint4*>(packed_w + static_cast<std::size_t>(col) * kwords + f * 4) = v;
    } else {
        const int g = f - nf;                        // one scale per unit (scalar, always aligned)
        if (g < kgroups) packed_s[static_cast<std::size_t>(col) * kgroups + g] = scales[static_cast<std::size_t>(col) * kgroups + g];
    }
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int kwords = k / 8;
    const int kgroups = k / W4_GROUP;
    const int units = kwords / 4 + kgroups;
    const dim3 grid(1, static_cast<unsigned>(n), static_cast<unsigned>((units + 127) / 128));
    w4a16_copy_kernel<<<grid, 128, 0, stream>>>(qweight, scales, packed_w, packed_s, n, kwords, kgroups);
}

// ------------------------------------------------------------------ hot kernel
// Each thread owns one output column; the four words of a 16 B fetch go to four FP32
// accumulators, so the 32 products of a fetch are folded in k order without extra rounding.
template <int BM>
__global__ __launch_bounds__(512) void w4a16_gemm_kernel(const __half* __restrict__ x,
                                                         const unsigned int* __restrict__ packed_w,
                                                         const __half* __restrict__ scales, __half* __restrict__ y,
                                                         int n, int m, int kwords, int kgroups) {
    const int col0 = blockIdx.x * 512;
    const int row0 = blockIdx.y * BM;
    const int sn = kwords / 4;                          // 16 B fetches per column

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int mycol = col0 + wid * 32 + lane;           // one column per thread
    const bool ok = (mycol < n);
    const int gof = kwords * 8;

    // read-only weight stream: 16 B (4 words = 32 weights) per fetch, so the four words of a
    // fetch land in four FP32 accumulators and the nibbles peel in k order.
    const unsigned int* const wp = packed_w + static_cast<std::size_t>(ok ? mycol : 0) * kwords;
    const __half* const sp = scales + static_cast<std::size_t>(ok ? mycol : 0) * kgroups;

    float acc[BM][4];
#pragma unroll
    for (int i = 0; i < BM; ++i)
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) acc[i][kk] = 0.f;

    for (int f = 0; f < sn; ++f) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wp + static_cast<std::size_t>(f) * 4);
        const int kb = f * KSTEP;
        const int g = f * KSTEP / W4_GROUP;            // one scale group per four fetches
        const float sc = __half2float(__ldg(sp + g));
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

    if (!ok) return;
#pragma unroll
    for (int i = 0; i < BM; ++i) {
        const int grow = row0 + i;
        if (grow >= m) break;
        const float v = acc[i][0] + acc[i][1] + acc[i][2] + acc[i][3];
        y[static_cast<std::size_t>(grow) * n + mycol] = __float2half_rn(v);
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const int kwords = k / 8;
    const int kgroups = k / W4_GROUP;                   // scale groups per column
    const int bm = m <= 1 ? 1 : (m <= 2 ? 2 : (m <= 4 ? 4 : (m <= 8 ? 8 : (m <= 16 ? 16 : 32))));
    // one block per (512-column strip, bm rows); the block walks the whole k range, so there
    // is no split-k and y is written exactly once per element
    const int cols = (n + 511) / 512;
    const int rows = (m + bm - 1) / bm;
    const dim3 grid(static_cast<unsigned>(cols), static_cast<unsigned>(rows), 1);
#define W4LAUNCH(BMM) \
    w4a16_gemm_kernel<BMM><<<grid, 512, 0, stream>>>(x, packed_w, reinterpret_cast<const __half*>(packed_s), y, n, m, kwords, kgroups)
    if (bm == 1) W4LAUNCH(1);
    else if (bm == 2) W4LAUNCH(2);
    else if (bm == 4) W4LAUNCH(4);
    else if (bm == 8) W4LAUNCH(8);
    else if (bm == 16) W4LAUNCH(16);
    else W4LAUNCH(32);
#undef W4LAUNCH
}
