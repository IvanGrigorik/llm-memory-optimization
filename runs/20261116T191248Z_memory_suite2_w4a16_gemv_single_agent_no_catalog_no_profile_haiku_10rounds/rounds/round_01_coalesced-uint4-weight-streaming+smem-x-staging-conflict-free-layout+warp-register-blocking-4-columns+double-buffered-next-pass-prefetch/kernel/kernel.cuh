// W4A16 GEMV: warp-per-column-group, coalesced uint4 weight streaming, x staged in shared memory per 1024-k pass.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;   // weights per scale along k
constexpr int W4_C = 4;         // output columns per warp
constexpr int W4_WARPS = 8;     // warps per block
constexpr int W4_PASS = 1024;   // k covered per pass (32 lanes x 32 weights)

// Unpack 8 nibbles of w into (nibble - 8) using the 2^23 magic-number trick (exact).
__device__ __forceinline__ void w4_unpack(unsigned int w, float* f) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
        f[i] = __uint_as_float(((w >> (4 * i)) & 15u) | 0x4B000000u) - 8388616.0f;
}

template <int MP>
__device__ __forceinline__ void w4a16_body(const __half* __restrict__ x, const unsigned int* __restrict__ qweight,
                                           const __half* __restrict__ scales, float* __restrict__ y, int m, int n,
                                           int k, uint4* xs) {
    constexpr int C = W4_C;
    constexpr int NF = (MP * 128 + 255) / 256;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int colw = blockIdx.x * (W4_WARPS * C) + warp * C;
    const int K4 = k >> 5;                       // uint4 (32-weight) units per column
    const int G = k >> 7;                        // scale groups per column
    const int P = (k + W4_PASS - 1) / W4_PASS;   // passes
    const int kwords = k >> 3;

    const uint4* wcol[C];
    const __half* scol[C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
        const int col = min(colw + c, n - 1);
        wcol[c] = reinterpret_cast<const uint4*>(qweight + (size_t)col * kwords);
        scol[c] = scales + (size_t)col * G;
    }

    float acc[C][MP];
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < MP; ++r) acc[c][r] = 0.f;

    uint4 xr[NF];
    uint4 wc[C], wn[C];
    float sc[C], sn[C];

    // ---- prologue: pass 0 ----
#pragma unroll
    for (int j = 0; j < NF; ++j) {
        const int f = tid + j * 256;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (f < MP * 128) {
            const int r = f >> 7, q = f & 127;
            const int kk = q * 8;
            if (r < m && kk < k) v = *reinterpret_cast<const uint4*>(x + (size_t)r * k + kk);
        }
        xr[j] = v;
    }
#pragma unroll
    for (int j = 0; j < NF; ++j) {
        const int f = tid + j * 256;
        if (f < MP * 128) {
            const int r = f >> 7, q = f & 127;
            const int idx = ((q & 3) << 5) | (q >> 2);
            xs[r * 128 + idx] = xr[j];
        }
    }
    {
        const int u = lane;
        const bool ok = u < K4;
#pragma unroll
        for (int c = 0; c < C; ++c) {
            wc[c] = make_uint4(0, 0, 0, 0);
            sc[c] = 0.f;
            if (ok) {
                wc[c] = wcol[c][u];
                sc[c] = __half2float(scol[c][lane >> 2]);
            }
        }
    }
    __syncthreads();

    for (int p = 0; p < P; ++p) {
        const int b = p & 1;
        const bool has_next = (p + 1 < P);
        if (has_next) {
            // prefetch x (global->regs) and weights for pass p+1
#pragma unroll
            for (int j = 0; j < NF; ++j) {
                const int f = tid + j * 256;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (f < MP * 128) {
                    const int r = f >> 7, q = f & 127;
                    const int kk = (p + 1) * W4_PASS + q * 8;
                    if (r < m && kk < k) v = *reinterpret_cast<const uint4*>(x + (size_t)r * k + kk);
                }
                xr[j] = v;
            }
            const int u = (p + 1) * 32 + lane;
            const bool ok = u < K4;
#pragma unroll
            for (int c = 0; c < C; ++c) {
                wn[c] = make_uint4(0, 0, 0, 0);
                sn[c] = 0.f;
                if (ok) {
                    wn[c] = wcol[c][u];
                    sn[c] = __half2float(scol[c][(p + 1) * 8 + (lane >> 2)]);
                }
            }
        }

        // compute pass p from buffer b
#pragma unroll
        for (int c = 0; c < C; ++c) {
            float f[32];
            w4_unpack(wc[c].x, f);
            w4_unpack(wc[c].y, f + 8);
            w4_unpack(wc[c].z, f + 16);
            w4_unpack(wc[c].w, f + 24);
#pragma unroll
            for (int r = 0; r < MP; ++r) {
                const uint4* xp = xs + (b * MP + r) * 128 + lane;
                float part = 0.f;
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const uint4 xv = xp[t * 32];
                    const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
                    const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
                    const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
                    const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
                    part = fmaf(a0.x, f[t * 8 + 0], part);
                    part = fmaf(a0.y, f[t * 8 + 1], part);
                    part = fmaf(a1.x, f[t * 8 + 2], part);
                    part = fmaf(a1.y, f[t * 8 + 3], part);
                    part = fmaf(a2.x, f[t * 8 + 4], part);
                    part = fmaf(a2.y, f[t * 8 + 5], part);
                    part = fmaf(a3.x, f[t * 8 + 6], part);
                    part = fmaf(a3.y, f[t * 8 + 7], part);
                }
                acc[c][r] = fmaf(sc[c], part, acc[c][r]);
            }
        }

        if (has_next) {
            // store prefetched x into the other buffer (its last reader finished before the previous barrier)
#pragma unroll
            for (int j = 0; j < NF; ++j) {
                const int f = tid + j * 256;
                if (f < MP * 128) {
                    const int r = f >> 7, q = f & 127;
                    const int idx = ((q & 3) << 5) | (q >> 2);
                    xs[((b ^ 1) * MP + r) * 128 + idx] = xr[j];
                }
            }
#pragma unroll
            for (int c = 0; c < C; ++c) {
                wc[c] = wn[c];
                sc[c] = sn[c];
            }
        }
        __syncthreads();
    }

    // ---- reduce across the warp and write ----
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < MP; ++r) {
            float v = acc[c][r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            acc[c][r] = v;
        }
    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < C; ++c) {
            const int col = colw + c;
            if (col < n) {
#pragma unroll
                for (int r = 0; r < MP; ++r)
                    if (r < m) y[(size_t)r * n + col] = acc[c][r];
            }
        }
    }
}

__global__ void __launch_bounds__(W4_WARPS * 32, 2)
w4a16_gemv_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ qweight,
                  const __half* __restrict__ scales, float* __restrict__ y, int m, int n, int k) {
    extern __shared__ __align__(16) unsigned char w4_smem[];
    uint4* xs = reinterpret_cast<uint4*>(w4_smem);
    if (m <= 1)
        w4a16_body<1>(x, qweight, scales, y, m, n, k, xs);
    else if (m <= 2)
        w4a16_body<2>(x, qweight, scales, y, m, n, k, xs);
    else if (m <= 4)
        w4a16_body<4>(x, qweight, scales, y, m, n, k, xs);
    else if (m <= 8)
        w4a16_body<8>(x, qweight, scales, y, m, n, k, xs);
    else
        w4a16_body<16>(x, qweight, scales, y, m, n, k, xs);
}

inline void launch_w4a16_gemv(const __half* x, const unsigned int* qweight, const __half* scales, float* y, int m,
                              int n, int k, cudaStream_t stream) {
    const int mp = m <= 1 ? 1 : (m <= 2 ? 2 : (m <= 4 ? 4 : (m <= 8 ? 8 : 16)));
    const size_t smem = (size_t)mp * 2 * 128 * sizeof(uint4);  // two x buffers
    cudaFuncSetAttribute(reinterpret_cast<const void*>(w4a16_gemv_kernel),
                         cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    const int per_block = W4_WARPS * W4_C;
    const int grid = (n + per_block - 1) / per_block;
    w4a16_gemv_kernel<<<grid, W4_WARPS * 32, smem, stream>>>(x, qweight, scales, y, m, n, k);
}
