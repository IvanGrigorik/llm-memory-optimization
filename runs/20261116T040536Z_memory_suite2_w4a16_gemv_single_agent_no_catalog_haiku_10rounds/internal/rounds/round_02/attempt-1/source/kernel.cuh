// W4A16 GEMV: warp-cooperative 16B weight loads, x staged in shared memory per k-chunk.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k

// Convert 8 packed fp16 values (16 bytes) to float.
__device__ __forceinline__ void unpack8(uint4 v, float* f) {
    const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 t = __half22float2(h[i]);
        f[2 * i] = t.x;
        f[2 * i + 1] = t.y;
    }
}

// Block: 8 warps, each warp handles 4 columns. Lane l handles uint4 (32 weights) u = 32*chunk + l.
// x for a 1024-wide k chunk (4 rows) is staged in shared memory (double buffered), laid out so
// lane l reads a conflict-free 16B vector: index rr*128 + jp*32 + lane.
// launch_bounds(256,2) caps registers at 128 so two blocks fit per SM (more warps in flight).
__global__ void __launch_bounds__(256, 2)
w4a16_gemv_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ qweight,
                  const __half* __restrict__ scales, float* __restrict__ y, int m, int n, int k) {
    constexpr int C = 4;
    __shared__ uint4 sx[2][512];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row0 = blockIdx.y * 4;
    const int colBase = blockIdx.x * 32 + warp * C;
    const int kpu = k >> 5;      // uint4 per weight row
    const int kpg = k >> 7;      // scale groups per row
    const int nchunk = (k + 1023) >> 10;

    int col[C];
    bool cv[C];
#pragma unroll
    for (int t = 0; t < C; ++t) {
        col[t] = colBase + t;
        cv[t] = col[t] < n;
    }

    uint4 pre[2];
    // Fetch x chunk c (zero-filled outside rows < m and kk < k) into registers.
#define W4_FETCH(cc)                                                           \
    _Pragma("unroll") for (int q = 0; q < 2; ++q) {                            \
        const int idx = tid + q * 256;                                         \
        const int rr = idx >> 7;                                               \
        const int p = idx & 127;                                               \
        const int kk = (cc) * 1024 + 8 * p;                                    \
        const int r = row0 + rr;                                               \
        uint4 v = make_uint4(0u, 0u, 0u, 0u);                                  \
        if (r < m && kk < k)                                                   \
            v = *reinterpret_cast<const uint4*>(x + (size_t)r * k + kk);       \
        pre[q] = v;                                                            \
    }
#define W4_STORE(bb)                                                           \
    _Pragma("unroll") for (int q = 0; q < 2; ++q) {                            \
        const int idx = tid + q * 256;                                         \
        const int rr = idx >> 7;                                               \
        const int p = idx & 127;                                               \
        sx[bb][rr * 128 + (p & 3) * 32 + (p >> 2)] = pre[q];                   \
    }

    W4_FETCH(0);
    W4_STORE(0);
    __syncthreads();

    float acc[C][4];
#pragma unroll
    for (int t = 0; t < C; ++t)
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) acc[t][rr] = 0.0f;

    int buf = 0;
    for (int c = 0; c < nchunk; ++c) {
        if (c + 1 < nchunk) W4_FETCH(c + 1);

        const int u = c * 32 + lane;
        const bool uv = u < kpu;
        uint4 W[C];
        float s[C];
#pragma unroll
        for (int t = 0; t < C; ++t) {
            const bool ok = cv[t] && uv;
            W[t] = make_uint4(0u, 0u, 0u, 0u);
            s[t] = 0.0f;
            if (ok) {
                const uint4* qw4 = reinterpret_cast<const uint4*>(qweight + (size_t)col[t] * (k >> 3));
                W[t] = __ldg(qw4 + u);
                s[t] = __half2float(scales[(size_t)col[t] * kpg + (u >> 2)]);
            }
        }

        float dot[C][4];
#pragma unroll
        for (int t = 0; t < C; ++t)
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) dot[t][rr] = 0.0f;

#pragma unroll
        for (int jp = 0; jp < 4; ++jp) {
            float xf[4][8];
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                uint4 v = sx[buf][rr * 128 + jp * 32 + lane];
                unpack8(v, xf[rr]);
            }
#pragma unroll
            for (int t = 0; t < C; ++t) {
                const unsigned int p = (jp == 0) ? W[t].x : (jp == 1) ? W[t].y : (jp == 2) ? W[t].z : W[t].w;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    // nibble -> float via magic bits: 2^23 + nib, minus (2^23 + 8) = nib - 8
                    const float nf = __int_as_float(0x4B000000u | ((p >> (4 * e)) & 15u)) - 8388616.0f;
#pragma unroll
                    for (int rr = 0; rr < 4; ++rr) dot[t][rr] = fmaf(xf[rr][e], nf, dot[t][rr]);
                }
            }
        }

#pragma unroll
        for (int t = 0; t < C; ++t)
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) acc[t][rr] = fmaf(s[t], dot[t][rr], acc[t][rr]);

        if (c + 1 < nchunk) W4_STORE(buf ^ 1);
        __syncthreads();
        buf ^= 1;
    }

#pragma unroll
    for (int t = 0; t < C; ++t) {
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            float v = acc[t][rr];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            const int r = row0 + rr;
            if (lane == 0 && cv[t] && r < m) y[(size_t)r * n + col[t]] = v;
        }
    }
#undef W4_FETCH
#undef W4_STORE
}

inline void launch_w4a16_gemv(const __half* x, const unsigned int* qweight, const __half* scales, float* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + 31) / 32, (m + 3) / 4);
    w4a16_gemv_kernel<<<grid, 256, 0, stream>>>(x, qweight, scales, y, m, n, k);
}
