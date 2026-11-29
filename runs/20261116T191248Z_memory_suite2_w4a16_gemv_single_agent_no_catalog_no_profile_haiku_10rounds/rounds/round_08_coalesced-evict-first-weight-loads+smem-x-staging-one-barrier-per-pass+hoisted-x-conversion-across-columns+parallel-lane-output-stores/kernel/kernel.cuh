// W4A16 GEMV: warp-per-column-group, coalesced uint4 weight streaming, x staged in shared memory per 1024-k pass.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;   // weights per scale along k
constexpr int W4_C = 4;         // output columns per warp
constexpr int W4_WARPS = 8;     // warps per block
constexpr int W4_THREADS = W4_WARPS * 32;
constexpr int W4_PASS = 1024;   // k covered per pass (32 lanes x 32 weights)

// Unpack 8 nibbles of w into (nibble - 8) using the 2^23 magic-number trick (exact).
__device__ __forceinline__ void w4_unpack(unsigned int w, float* f) {
#pragma unroll
    for (int i = 0; i < 8; ++i)
        f[i] = __uint_as_float(((w >> (4 * i)) & 15u) | 0x4B000000u) - 8388616.0f;
}

// Streaming (evict-first) load for weights, which are read exactly once.
__device__ __forceinline__ uint4 w4_ldstream(const uint4* p) {
    return __ldcs(p);
}

template <int MP>
__device__ __forceinline__ void w4a16_body(const __half* __restrict__ x, const unsigned int* __restrict__ qweight,
                                           const __half* __restrict__ scales, float* __restrict__ y, int m, int n,
                                           int k, uint4* xs) {
    constexpr int C = W4_C;
    constexpr int NT = W4_THREADS;
    constexpr int NF = (MP * 128 + NT - 1) / NT;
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
        const int f = tid + j * NT;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (f < MP * 128) {
            const int r = f >> 7, q = f & 127;
            const int kk = q * 8;
            if (r < m && kk < k) v = __ldg(reinterpret_cast<const uint4*>(x + (size_t)r * k + kk));
        }
        xr[j] = v;
    }
#pragma unroll
    for (int j = 0; j < NF; ++j) {
        const int f = tid + j * NT;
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
                wc[c] = w4_ldstream(wcol[c] + u);
                sc[c] = __half2float(__ldg(scol[c] + (lane >> 2)));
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
                const int f = tid + j * NT;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (f < MP * 128) {
                    const int r = f >> 7, q = f & 127;
                    const int kk = (p + 1) * W4_PASS + q * 8;
                    if (r < m && kk < k) v = __ldg(reinterpret_cast<const uint4*>(x + (size_t)r * k + kk));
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
                    wn[c] = w4_ldstream(wcol[c] + u);
                    sn[c] = __half2float(__ldg(scol[c] + (p + 1) * 8 + (lane >> 2)));
                }
            }
        }

        // compute pass p from buffer b: x unit t (shared by all columns) is converted once,
        // then reused against each column's unpacked word t.
        float part[C][MP];
#pragma unroll
        for (int c = 0; c < C; ++c)
#pragma unroll
            for (int r = 0; r < MP; ++r) part[c][r] = 0.f;

        const uint4* xbase = xs + b * MP * 128 + lane;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            float xv[MP][8];
#pragma unroll
            for (int r = 0; r < MP; ++r) {
                const uint4 hv = xbase[r * 128 + t * 32];
                const float2 a0 = __half22float2(*reinterpret_cast<const __half2*>(&hv.x));
                const float2 a1 = __half22float2(*reinterpret_cast<const __half2*>(&hv.y));
                const float2 a2 = __half22float2(*reinterpret_cast<const __half2*>(&hv.z));
                const float2 a3 = __half22float2(*reinterpret_cast<const __half2*>(&hv.w));
                xv[r][0] = a0.x; xv[r][1] = a0.y; xv[r][2] = a1.x; xv[r][3] = a1.y;
                xv[r][4] = a2.x; xv[r][5] = a2.y; xv[r][6] = a3.x; xv[r][7] = a3.y;
            }
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const unsigned int wt = (t == 0) ? wc[c].x : (t == 1) ? wc[c].y : (t == 2) ? wc[c].z : wc[c].w;
                float f[8];
                w4_unpack(wt, f);
#pragma unroll
                for (int r = 0; r < MP; ++r)
#pragma unroll
                    for (int i = 0; i < 8; ++i) part[c][r] = fmaf(xv[r][i], f[i], part[c][r]);
            }
        }
#pragma unroll
        for (int c = 0; c < C; ++c)
#pragma unroll
            for (int r = 0; r < MP; ++r) acc[c][r] = fmaf(sc[c], part[c][r], acc[c][r]);

        if (has_next) {
            // store prefetched x into the other buffer (its last reader finished before the previous barrier)
#pragma unroll
            for (int j = 0; j < NF; ++j) {
                const int f = tid + j * NT;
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

    // ---- reduce across the warp; lanes write the C*MP results in parallel (strided by 32) ----
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < MP; ++r) {
            float v = acc[c][r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            acc[c][r] = v;
        }
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int r = 0; r < MP; ++r) {
            if (lane == ((c * MP + r) & 31)) {
                const int col = colw + c;
                if (col < n && r < m && (c * MP + r) < 32 * ((c * MP + r) / 32 + 1)) {
                    y[(size_t)r * n + col] = acc[c][r];
                }
            }
        }
}

__global__ void __launch_bounds__(W4_THREADS, 2)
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
    w4a16_gemv_kernel<<<grid, W4_THREADS, smem, stream>>>(x, qweight, scales, y, m, n, k);
}
