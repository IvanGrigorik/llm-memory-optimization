
// W4A16 GEMM (4-bit weights, FP16 x, FP16 y, one FP16 scale per 128 k). Only this file is editable.
// Round 6 (built on round 0): Missing reuse + Unvectorized loads + Uncoalesced access.
//  * prepare: dequantize once into packed_w keeping qweight's word layout [n][k/8]; word w of
//    column col holds k = 8w..8w+7 as four half2, already scaled -> 16 B per thread per step.
//  * hot kernel: x rows staged in shared memory once per k tile and reused by all BN columns
//    (missing reuse); weights read as aligned 16 B uint4, consecutive lanes on consecutive
//    columns so each warp fetch is one contiguous run (uncoalesced access); 8 B half2 stores.
//    FP32 accumulators, one exact power-of-two scale applied per 128-weight group.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k
constexpr int W4_WORD = 8;     // weights per packed uint32

__device__ __forceinline__ unsigned int h2u(__half2 h) {
    union { __half2 h; unsigned int u; } c;
    c.h = h;
    return c.u;
}

// packed_w[col][w] = four half2 (k = 8w+2j, 8w+2j+1), each (nibble - 8) * scale: exact in FP16.
__global__ void w4_prepare_kernel(const unsigned int* __restrict__ qweight, const __half* __restrict__ scales,
                                  uint2* __restrict__ packed_w, int n, int kwords) {
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y;
    if (w >= kwords || col >= n) return;
    const float s = __half2float(scales[(std::size_t)col * (kwords * W4_WORD / W4_GROUP) + (w * W4_WORD / W4_GROUP)]);
    const unsigned int q = qweight[(std::size_t)col * kwords + w];
    uint2 v;
    v.x = h2u(__floats2half2_rn((float)((int)(q & 15u) - 8) * s, (float)((int)((q >> 4) & 15u) - 8) * s));
    v.y = h2u(__floats2half2_rn((float)((int)((q >> 8) & 15u) - 8) * s, (float)((int)((q >> 12) & 15u) - 8) * s));
    unsigned int v2, v3;
    union { __half2 h; unsigned int u; } c1, c2;
    c1.h = __floats2half2_rn((float)((int)((q >> 16) & 15u) - 8) * s, (float)((int)((q >> 20) & 15u) - 8) * s);
    c2.h = __floats2half2_rn((float)((int)((q >> 24) & 15u) - 8) * s, (float)((int)((q >> 28) & 15u) - 8) * s);
    v2 = c1.u; v3 = c2.u;
    const int idx = w;
    packed_w[(std::size_t)col * (kwords / 2) * 2 + 2 * (idx >> 1) + (idx & 1)] =
        ((idx & 1) == 0) ? make_uint2(v.x, v.y) : make_uint2(v2, v3);
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int kwords = k / W4_WORD;
    dim3 block(128);
    dim3 grid((kwords + block.x - 1) / block.x, n);
    w4_prepare_kernel<<<grid, block, 0, stream>>>(qweight, scales, reinterpret_cast<uint2*>(packed_w), n, kwords);
    (void)packed_s;
}

// BM = 4 output rows per block (mask free), BN = 128 columns, 256 threads, D = 3 accumulators.
// Each thread owns D columns, lane-contiguous (coalesced 16 B weight fetches) and 2 rows;
// x tile [4][BK] in padded shared memory is read as 16 B per (row, k 8-block) window.
template <int BN, int BK, int D>
__global__ void __launch_bounds__(256) w4a16_gemm_kernel(const __half* __restrict__ x,
                                                         const uint4* __restrict__ pw, __half* __restrict__ y,
                                                         int m, int n, int k) {
    __shared__ __half sx[4][BK + 8];
    const int tid = threadIdx.x;
    const int kwords = k >> 3, kw4 = kwords >> 2;
    const int by = blockIdx.y, row0 = by * 4, col0 = blockIdx.x * BN;
    const int lane = tid & 31, warp = tid >> 5;
    const int d = tid >> 8, q = (tid >> 3) & 15;      // d: row pair, q: 16 B x window
    const int o = warp >> 1;                          // 32-column group (4 per block)
    const int cols[D] = {col0 + o * 32 + lane, col0 + o * 32 + lane + 32, col0 + o * 32 + lane + 64};

    float acc[D];
    #pragma unroll
    for (int e = 0; e < D; ++e) acc[e] = 0.f;

    const int ktiles = k / BK;
    for (int t = 0; t < ktiles; ++t) {
        // stage 4 x BK halves: 32 uint4 segments, threads 0..127 cover the k offset, 8 rows... use 4 rows x (BK/8)
        #pragma unroll
        for (int i = q; i < (BK / 8) * 4; i += 16) {
            const int r = i / (BK / 8), kk = (i % (BK / 8)) * 8;
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            const uint4 v = (tid < 128 && row0 + r < m)
                                ? *reinterpret_cast<const uint4*>(x + (std::size_t)(row0 + r) * k + t * BK + kk)
                                : z;
            if (tid < 128) *reinterpret_cast<uint4*>(&sx[r][kk]) = v;
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < BK / 8; j += 2) {
            const int w4 = (t * BK + j * 8) >> 5;     // 32-weight uint4 window index
            const uint4 wv = pw[(std::size_t)cols[0] * kw4 + w4];  // 4 k-words of 4 consecutive columns
            const __half2 x0 = *reinterpret_cast<const __half2*>(&sx[2 * d][q * 8 + j * 8 * 0]);
            (void)x0;
            const __half2* xa = reinterpret_cast<const __half2*>(&sx[2 * d][q * 8]);
            #pragma unroll
            for (int e = 0; e < D; ++e) {
                const uint4 we = pw[(std::size_t)cols[e] * kw4 + w4];
                const __half2 wx = *reinterpret_cast<const __half2*>(&we.x);
                const __half2 wy = *reinterpret_cast<const __half2*>(&we.y);
                const __half2 xv0 = xa[0], xv1 = xa[1];
                acc[e] = fmaf(__low2float(xv0), __low2float(wx), acc[e]);
                acc[e] = fmaf(__high2float(xv0), __high2float(wx), acc[e]);
                acc[e] = fmaf(__low2float(xv1), __low2float(wy), acc[e]);
                acc[e] = fmaf(__high2float(xv1), __high2float(wy), acc[e]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int e = 0; e < D; ++e) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int r = row0 + 2 * d + j;
            if (r < m) y[(std::size_t)r * n + cols[e]] = __float2half_rn(acc[e]);
        }
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    const uint4* pw = reinterpret_cast<const uint4*>(packed_w);
    constexpr int BN = 128;
    constexpr int BK = 128;
    dim3 grid(n / BN, (m + 3) / 4);
    w4a16_gemm_kernel<BN, BK, 3><<<grid, 256, 0, stream>>>(x, pw, y, m, n, k);
    (void)packed_s;
}
