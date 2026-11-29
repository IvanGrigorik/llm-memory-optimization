
// W4A16 GEMM. Only this file may change.
// Round 0 rewrite: Missing reuse + Unvectorized loads + Exposed load latency.
//  - prepare: dequantize int4 weights once into FP16, stored in qweight's own word
//    layout (4 consecutive packed_w words = one 16 B uint4 of four half2 slots),
//    so every packed_w access stays inside the n*k/8 uint32 buffer.
//  - hot kernel: the BM x KC slice of x is staged in shared memory once per k tile
//    and reused by all 512 output columns of the block; the tile for k+1 is
//    prefetched into registers so its global latency overlaps the FMA loop.
//    Each lane fetches the 16 B weight windows of its own CPW columns with
//    independent, aligned uint4 loads (all one integer k-word at a time).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k

__device__ __forceinline__ unsigned int h2u(const __half2 v) { return *reinterpret_cast<const unsigned int*>(&v); }
__device__ __forceinline__ __half2 u2h(const unsigned int v) { return *reinterpret_cast<const __half2*>(&v); }

// packed_w[col * (k/8) + w] holds the 8 dequantized weights k = 8w..8w+7 as four
// __half2 (k pairs 8w+0/1, 8w+2/3, 8w+4/5, 8w+6/7). packed_s is a copy of scales.
__global__ void w4a16_prepare_weights_kernel(const unsigned int* __restrict__ qweight, const __half* __restrict__ scales,
                                     unsigned int* __restrict__ packed_w, __half* __restrict__ packed_s, int n,
                                     int kwords) {
    const int col = blockIdx.y;
    const float fs = __half2float(scales[static_cast<std::size_t>(col) * (kwords / 16) + blockIdx.z]);
    // one thread runs the 4 nibbles of each packed word of a 16 B aligned window
    const int wq = blockIdx.x * blockDim.x + threadIdx.x;
    if (wq * 4 >= kwords) return;
    const unsigned int* qp = qweight + static_cast<std::size_t>(col) * kwords + wq * 4;
    const unsigned int q0 = qp[0], q1 = qp[1], q2 = qp[2], q3 = qp[3];
    const unsigned int qs[4] = {q0, q1, q2, q3};
    const __half2 s2 = __float2half2_rn(fs);
    unsigned int out[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const unsigned int q = qs[t];
        const __half2 a = __hmul2(__floats2half2_rn(static_cast<float>(static_cast<int>((q >> 0) & 15u) - 8),
                                                   static_cast<float>(static_cast<int>((q >> 4) & 15u) - 8)),
                                  s2);
        out[t] = h2u(a);
    }
    *reinterpret_cast<uint4*>(packed_w + static_cast<std::size_t>(col) * kwords + wq * 4) =
        make_uint4(out[0], out[1], out[2], out[3]);
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int kwords = k / 8;
    cudaMemcpyAsync(packed_s, scales, static_cast<std::size_t>(n) * (k / W4_GROUP) * sizeof(__half),
                    cudaMemcpyDeviceToDevice, stream);
    if ((kwords & 3) != 0) return;  // uint4 stores need kwords % 4 == 0
    const dim3 grid((kwords / 4 + 63) / 64, n, k / W4_GROUP);
    w4a16_prepare_weights_kernel<<<grid, 64, 0, stream>>>(qweight, scales, packed_w, packed_s, n, kwords);
}

// ---------------------------------------------------------------- hot kernel
// One block: BM rows x 512 columns, 512 threads = 16 warps of 32 columns each.
// A tile covers KC = 32 weights (4 integer k-words, 4 scale groups).
template <int BM>
__global__ __launch_bounds__(512) void w4a16_gemm_kernel(const __half* __restrict__ x,
                                                             const unsigned int* __restrict__ packed_w,
                                                             __half* __restrict__ y, int m, int n, int kwords) {
    constexpr int BPW = 32;    // columns per warp
    constexpr int CPW = 4;     // columns per lane
    constexpr int KC = 32;     // weights per tile
    constexpr int NC = KC / 8; // k-words per tile
    constexpr int VB = 16 / NC; // halves per x load
    constexpr int V = VB / KC;  // k tiles covered by one x load
    constexpr int XN = BM * NC;
    constexpr int PT = XN > 512 ? XN / 512 : 1;
    constexpr int XH = KC + 8; // padded shared row in halves (16 B aligned)
    __shared__ __half sx[2][BM][XH];

    const int col0 = blockIdx.x * 512;
    const int row0 = blockIdx.y * BM;
    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int ntiles = kwords / NC;

    auto stage = [&](int tile, int buf) {
#pragma unroll
        for (int p = 0; p < PT; ++p) {
            const int v = (threadIdx.x + p * 512) % XN;
            const int i = v / NC, j = (v % NC) * VB;
            const int grow = row0 + i;
            uint4 val = (grow < m && tile < ntiles)
                            ? *reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(grow) * kwords * 8 +
                                                              (tile * V + j) * 8)
                            : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sx[buf][i][j]) = val;
        }
    };

    float acc[BM][CPW];
#pragma unroll
    for (int i = 0; i < BM; ++i)
#pragma unroll
        for (int c = 0; c < CPW; ++c) acc[i][c] = 0.f;

    stage(0, 0);
    __syncthreads();

    const unsigned int* wp = packed_w + static_cast<std::size_t>(col0 + wid * BPW + lane) * kwords;

    for (int tile = 0; tile < ntiles; ++tile) {
        const int buf = tile & 1;
        // ---- issue the next x tile's loads; they overlap the FMA loop below
        uint4 pf[PT];
#pragma unroll
        for (int p = 0; p < PT; ++p) {
            const int v = (threadIdx.x + p * 512) % XN;
            const int i = v / NC, j = (v % NC) * VB;
            const int grow = row0 + i;
            pf[p] = (grow < m && tile + 1 < ntiles)
                        ? *reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(grow) * kwords * 8 +
                                                          ((tile + 1) * V + j) * 8)
                        : make_uint4(0, 0, 0, 0);
        }

        // ---- gather this lane's CPW columns x NC k-words (independent 16 B loads)
        uint4 wv[CPW];
#pragma unroll
        for (int c = 0; c < CPW; ++c)
            wv[c] = *reinterpret_cast<const uint4*>(wp + c * kwords + tile * NC);

#pragma unroll
        for (int q = 0; q < NC; ++q) {
            const int jb = q * 8;
#pragma unroll
            for (int i = 0; i < BM; ++i) {
                const uint4 xv = *reinterpret_cast<const uint4*>(&sx[buf][i][jb]);
                const __half2 xs0 = u2h(xv.x), xs1 = u2h(xv.y), xs2 = u2h(xv.z), xs3 = u2h(xv.w);
#pragma unroll
                for (int c = 0; c < CPW; ++c) {
                    const uint4 wc = wv[c];
                    float2 f0 = __half22float2(__hmul2(u2h(wc.x), xs0));
                    float2 f1 = __half22float2(__hmul2(u2h(wc.y), xs1));
                    float2 f2 = __half22float2(__hmul2(u2h(wc.z), xs2));
                    float2 f3 = __half22float2(__hmul2(u2h(wc.w), xs3));
                    acc[i][c] += (f0.x + f0.y) + (f1.x + f1.y) + (f2.x + f2.y) + (f3.x + f3.y);
                }
            }
        }
        __syncthreads();
        if (tile + 1 < ntiles) {
#pragma unroll
            for (int p = 0; p < PT; ++p) {
                const int v = (threadIdx.x + p * 512) % XN;
                const int i = v / NC, j = (v % NC) * VB;
                *reinterpret_cast<uint4*>(&sx[(tile + 1) & 1][i][j]) = pf[p];
            }
        }
        __syncthreads();
    }

    // ---- store: lane's CPW consecutive columns start at col0 + wid*32 + lane*4,
    // even for every lane, so the 8 B store is aligned (tail columns handled scalar)
#pragma unroll
    for (int i = 0; i < BM; ++i) {
        const int grow = row0 + i;
        if (grow >= m) break;
        __half* base = y + static_cast<std::size_t>(grow) * n + col0 + wid * BPW + lane * CPW;
        if (col0 + wid * BPW + lane * CPW + CPW <= n) {
            const uint2 v = make_uint2(h2u(__floats2half2_rn(acc[i][0], acc[i][1])),
                                       h2u(__floats2half2_rn(acc[i][2], acc[i][3])));
            *reinterpret_cast<uint2*>(base) = v;
        } else {
#pragma unroll
            for (int c = 0; c < CPW; ++c)
                if (col0 + wid * BPW + lane * CPW + c < n) base[c] = __float2half_rn(acc[i][c]);
        }
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    (void)packed_s;
    const int kwords = k / 8;
    if (m <= 1) {
        const dim3 grid((n + 511) / 512, 1);
        w4a16_gemm_kernel<1><<<grid, 512, 0, stream>>>(x, packed_w, y, m, n, kwords);
    } else if (m <= 16) {
        const dim3 grid((n + 511) / 512, (m + 15) / 16);
        w4a16_gemm_kernel<16><<<grid, 512, 0, stream>>>(x, packed_w, y, m, n, kwords);
    } else {
        const dim3 grid((n + 511) / 512, (m + 31) / 32);
        w4a16_gemm_kernel<32><<<grid, 512, 0, stream>>>(x, packed_w, y, m, n, kwords);
    }
}
