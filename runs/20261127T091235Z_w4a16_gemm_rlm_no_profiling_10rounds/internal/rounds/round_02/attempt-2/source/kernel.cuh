// W4A16 GEMM (4-bit weights, FP16 activations, FP16 output). Only this file is editable.
// Round 2 (built on the baseline): the weights are dequantized once in prepare_w4a16_weights into an interleaved
// [k/16][n] float4 layout, so the hot kernel reads 16 B of already-dequantized weights per column and does no
// nibble unpacking; x is staged into shared memory once (per 16-row tile) and reused by many output columns;
// four independent weight streams are in flight before their first use to cover the load latency.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k
constexpr int BM = 16;         // rows of y per block
constexpr int TN = 32;         // output columns per k-warp
constexpr int WS = 8;          // warps along k
constexpr int THREADS = 256;
constexpr int TILEK = 16;      // k elements per iteration (2 scale groups, floats)
constexpr int TX = TILEK + 2;  // padded shared x row length

// Repack + dequantize: packed_w[k/16][n] as float4 (k values 16s..16s+15 of column col).
__global__ void pack_w4a16_kernel(const unsigned int* __restrict__ qweight, const __half* __restrict__ scales,
                                  float* __restrict__ pw, int n, int k, int steps) {
    const int kwords = k >> 3;
    const int ng = k / W4_GROUP;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int s = blockIdx.y * blockDim.y + threadIdx.y;  // chunk of 16 k values
    if (col >= n || s >= steps) return;
    const unsigned int* w = qweight + static_cast<std::size_t>(col) * kwords;
    const __half* sc = scales + static_cast<std::size_t>(col) * ng;
    float v[16];
    int kk = s * 16;
    for (int u = 0; u < 2; ++u, kk += 8) {
        const unsigned int q = w[kk >> 3];
        const float sca = __half2float(sc[kk >> 7]);
#pragma unroll
        for (int j = 0; j < 8; ++j)
            v[u * 8 + j] = static_cast<float>(static_cast<int>((q >> (4 * j)) & 15u) - 8) * sca;
    }
    float* dst = pw + (static_cast<std::size_t>(s) * n + col) * 16;
    *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(v[4], v[5], v[6], v[7]);
    *reinterpret_cast<float4*>(dst + 8) = make_float4(v[8], v[9], v[10], v[11]);
    *reinterpret_cast<float4*>(dst + 12) = make_float4(v[12], v[13], v[14], v[15]);
}

__device__ __forceinline__ float4 __half42float4(const __half* p) {
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(p));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(p + 2));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__global__ void __launch_bounds__(THREADS) w4a16_gemm_kernel(const __half* __restrict__ x,
                                                             const float* __restrict__ PW,
                                                             __half* __restrict__ y,
                                                             int nrow, int row0, int n, int k) {
    // shared x tile: [4 pads][BM][TX] so that a thread walking along m from a 16 B-aligned base never straddles
    __shared__ __half sx[4][BM][TX];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kchunk = warp;          // 4 chunks of 4 k elements, shared by all column groups
    const int col = blockIdx.x * TN + (tid & 7) * 4;

    const int steps = k >> 4;
    const int base = (blockIdx.x * TN + (tid & 7) * 4) * 16 + 4 * kchunk;
    const int kv = (tid >> 4) & 7;    // k-chunk index in the x tile

    // Stage the x tile: 16 B per lane covering 8 of the 16 k values of one row.
    {
        const int r = lane;           // row
        const int guard = (lane >= 4) ? lane : 4;
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        const int row = row0 + r;
        if (row < nrow) {
            const __half* src = x + static_cast<std::size_t>(row) * k;
            *reinterpret_cast<uint4*>(&sx[0][r][kv * 8]) = *reinterpret_cast<const uint4*>(src + kv * 8);
            *reinterpret_cast<uint4*>(&sx[1][r][kv * 8]) = *reinterpret_cast<const uint4*>(src + guard * 8);
            *reinterpret_cast<uint4*>(&sx[2][r][kv * 8]) = *reinterpret_cast<const uint4*>(src + 8 + kv * 8);
            *reinterpret_cast<uint4*>(&sx[3][r][kv * 8]) = *reinterpret_cast<const uint4*>(src + 8 + guard * 8);
        } else {
            *reinterpret_cast<uint4*>(&sx[0][r][kv * 8]) = z;
            *reinterpret_cast<uint4*>(&sx[1][r][kv * 8]) = z;
            *reinterpret_cast<uint4*>(&sx[2][r][kv * 8]) = z;
            *reinterpret_cast<uint4*>(&sx[3][r][kv * 8]) = z;
        }
    }
    __syncthreads();

    float4 acc[BM];
#pragma unroll
    for (int i = 0; i < BM; ++i) acc[i] = make_float4(0.f, 0.f, 0.f, 0.f);

    const int pad = kchunk;

#define AX(r) __half42float4(&sx[pad][(r)][kchunk * 4])
    const long stride = (long)WS * n * 4;   // 4 floats per column per step, n columns per step
    const long pbase = (long)(base >> 2) * 4;
    int s = warp;                     // warp handles chunks s, s+WS, ...
    if (s < steps) {
        long off = (long)s * n * 4 + pbase;
        float4 w0 = *reinterpret_cast<const float4*>(PW + off);
        float4 w1 = make_float4(0.f, 0.f, 0.f, 0.f), w2 = w1, w3 = w1;
        if (s + 3 * WS < steps) {
            const float4* p = reinterpret_cast<const float4*>(PW + off);
            const int f = (int)(stride >> 2);   // float4 offset per WS steps
            w1 = p[f];
            w2 = p[2 * f];
            w3 = p[3 * f];
        } else if (s + 2 * WS < steps) {
            const float4* p = reinterpret_cast<const float4*>(PW + off);
            const int f = (int)(stride >> 2);
            w1 = p[f];
            w2 = p[2 * f];
        } else if (s + WS < steps) {
            w1 = reinterpret_cast<const float4*>(PW + off)[(int)(stride >> 2)];
        }
        for (; s < steps; s += 4 * WS) {
#pragma unroll
            for (int r = 0; r < BM; ++r) {
                float4 a = AX(r);
                acc[r].x = fmaf(a.x, w0.x, acc[r].x);
                acc[r].y = fmaf(a.y, w0.y, acc[r].y);
                acc[r].z = fmaf(a.z, w0.z, acc[r].z);
                acc[r].w = fmaf(a.w, w0.w, acc[r].w);
            }
            // issue the next four weight vectors, then consume w1..w3 so the loads overlap the FMAs
            const long offn = (long)(s + 4 * WS) * n * 4 + pbase;
            const float4* p = reinterpret_cast<const float4*>(PW + offn);
            const int f = (int)(stride >> 2);
            const int sn = s + 4 * WS;
            float4 n0 = make_float4(0.f, 0.f, 0.f, 0.f), n1 = n0, n2 = n0, n3 = n0;
            if (sn < steps) {
                n0 = p[0];
                if (sn + WS < steps) n1 = p[f];
                if (sn + 2 * WS < steps) n2 = p[2 * f];
                if (sn + 3 * WS < steps) n3 = p[3 * f];
            }
#pragma unroll
            for (int r = 0; r < BM; ++r) {
                float4 a = AX(r);
                acc[r].x = fmaf(a.x, w1.x, acc[r].x);
                acc[r].y = fmaf(a.y, w1.y, acc[r].y);
                acc[r].z = fmaf(a.z, w1.z, acc[r].z);
                acc[r].w = fmaf(a.w, w1.w, acc[r].w);
            }
#pragma unroll
            for (int r = 0; r < BM; ++r) {
                float4 a = AX(r);
                acc[r].x = fmaf(a.x, w2.x, acc[r].x);
                acc[r].y = fmaf(a.y, w2.y, acc[r].y);
                acc[r].z = fmaf(a.z, w2.z, acc[r].z);
                acc[r].w = fmaf(a.w, w2.w, acc[r].w);
            }
#pragma unroll
            for (int r = 0; r < BM; ++r) {
                float4 a = AX(r);
                acc[r].x = fmaf(a.x, w3.x, acc[r].x);
                acc[r].y = fmaf(a.y, w3.y, acc[r].y);
                acc[r].z = fmaf(a.z, w3.z, acc[r].z);
                acc[r].w = fmaf(a.w, w3.w, acc[r].w);
            }
            w0 = n0; w1 = n1; w2 = n2; w3 = n3;
        }
    }
    __syncthreads();

    {
        const int c = col;
#pragma unroll
        for (int r = 0; r < BM; ++r) {
            const int row = row0 + r;
            if (row < nrow)
                *reinterpret_cast<float2*>(y + static_cast<std::size_t>(row) * n + c) =
                    make_float2(acc[r].x + acc[r].y, acc[r].z + acc[r].w);
        }
    }
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    // packed_w (n*k/8 uints) is reinterpreted as n*k floats: [k/16][n] float4 dequantized weights.
    const int steps = k / 16;
    const dim3 block(128, 4);
    const dim3 grid((n + 127) / 128, (steps + 3) / 4);
    pack_w4a16_kernel<<<grid, block, 0, stream>>>(qweight, scales, reinterpret_cast<float*>(packed_w), n, k, steps);
    cudaMemcpyAsync(packed_s, scales, static_cast<std::size_t>(n) * (k / W4_GROUP) * sizeof(__half),
                    cudaMemcpyDeviceToDevice, stream);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const float* pw = reinterpret_cast<const float*>(packed_w);
    const int tx = (n + TN - 1) / TN;
    for (int r0 = 0; r0 < m; r0 += BM) {
        const int rows = (m - r0 < BM) ? (m - r0) : BM;
        w4a16_gemm_kernel<<<tx, THREADS, 0, stream>>>(x, pw, y, rows, r0, n, k);
    }
}
