// W4A16 GEMM (4-bit weights, FP16 activations, FP16 output). Only this file is editable.
// Round 2 (built on the baseline): the weights are dequantized once in prepare_w4a16_weights into an interleaved
// [col][k/8] int2 layout (8 dequantized halves per 16 B, same total size as qweight), which lets the hot kernel read
// 16 B of already-dequantized weights per column with no nibble unpacking; x is staged once into
// shared memory per 16-row tile and reused by many output columns; four independent weight streams are in flight
// before their first use to cover the load latency.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k
constexpr int BM = 16;         // rows of y per block
constexpr int TN = 32;         // output columns per k-warp
constexpr int WS = 8;          // warps along k
constexpr int THREADS = 256;
constexpr int TILEK = 16;      // k elements per shared x tile
constexpr int TX = TILEK + 2;  // padded shared x row length

__device__ __forceinline__ unsigned int pack2half(__half a, __half b) {
    const __half2 ab = __halves2half2(a, b);
    return static_cast<unsigned int>(__half_as_ushort(ab.y)) << 16 | static_cast<unsigned int>(__half_as_ushort(ab.x));
}

// Repack + dequantize: packed_w[col][k/8] as int2 = 8 dequantized halves for kk = 8w .. 8w+7 (same size as qweight).
__global__ void pack_w4a16_kernel(const unsigned int* __restrict__ qweight, const __half* __restrict__ scales,
                                  int2* __restrict__ pw, int n, int k, int words) {
    const int kwords = k >> 3;
    const int ng = k / W4_GROUP;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int w = blockIdx.y * blockDim.y + threadIdx.y;  // one word = 8 k values
    if (col >= n || w >= words) return;
    const unsigned int q = qweight[static_cast<std::size_t>(col) * kwords + w];
    const float sca = __half2float(scales[static_cast<std::size_t>(col) * ng + (w >> 4)]);
    __half v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        v[j] = __float2half_rn(static_cast<float>(static_cast<int>((q >> (4 * j)) & 15u) - 8) * sca);
    int2 o;
    o.x = pack2half(v[0], v[1]);
    o.y = pack2half(v[2], v[3]);
    pw[static_cast<std::size_t>(col) * kwords + w] = o;
}

__device__ __forceinline__ float4 __half42float4(const __half* p) {
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(p));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(p + 2));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__global__ void __launch_bounds__(THREADS) w4a16_gemm_kernel(const __half* __restrict__ x,
                                                             const int2* __restrict__ PW,
                                                             __half* __restrict__ y,
                                                             int nrow, int row0, int n, int k) {
    // shared x tile: [4 pads][BM][TX] so a thread walking along m from a 16 B-aligned base never straddles a branch
    __shared__ __half sx[4][BM][TX];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kchunk = warp;          // 4 chunks of 4 k elements, shared by all column groups
    const int col = blockIdx.x * TN + (tid & 7) * 4;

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
    // one weight vector = 8 halves = k values 8w..8w+7 of one column (the 4 columns of a group stay contiguous)
#define AX(r) __half42float4(&sx[pad][(r)][kchunk * 4])
#define LOADW(off) __half42float4(reinterpret_cast<const __half*>(PW) + (off))

    const int steps = k >> 3;                   // 8 k values per weight vector
    const long pbase = (long)col * k;
    const long stride = (long)WS * n * 8;       // halves per WS vectors for one column
    int v8 = warp;                              // warp handles vectors v8, v8+WS, ...
    if (v8 < steps) {
        float4 w0 = LOADW((long)v8 * n * 8 + pbase);
        float4 w1 = make_float4(0.f, 0.f, 0.f, 0.f), w2 = w1, w3 = w1;
        if (v8 + 3 * WS < steps) {
            w1 = LOADW((long)(v8 + WS) * n * 8 + pbase);
            w2 = LOADW((long)(v8 + 2 * WS) * n * 8 + pbase);
            w3 = LOADW((long)(v8 + 3 * WS) * n * 8 + pbase);
        } else if (v8 + 2 * WS < steps) {
            w1 = LOADW((long)(v8 + WS) * n * 8 + pbase);
            w2 = LOADW((long)(v8 + 2 * WS) * n * 8 + pbase);
        } else if (v8 + WS < steps) {
            w1 = LOADW((long)(v8 + WS) * n * 8 + pbase);
        }
        for (; v8 < steps; v8 += 4 * WS) {
#pragma unroll
            for (int r = 0; r < BM; ++r) {
                float4 a = AX(r);
                acc[r].x = fmaf(a.x, w0.x, acc[r].x);
                acc[r].y = fmaf(a.y, w0.y, acc[r].y);
                acc[r].z = fmaf(a.z, w0.z, acc[r].z);
                acc[r].w = fmaf(a.w, w0.w, acc[r].w);
            }
            // issue the next four weight vectors, then consume w1..w3 so the loads overlap the FMAs
            const int sn = v8 + 4 * WS;
            float4 n0 = make_float4(0.f, 0.f, 0.f, 0.f), n1 = n0, n2 = n0, n3 = n0;
            if (sn < steps) {
                n0 = LOADW((long)sn * n * 8 + pbase);
                if (sn + WS < steps) n1 = LOADW((long)(sn + WS) * n * 8 + pbase);
                if (sn + 2 * WS < steps) n2 = LOADW((long)(sn + 2 * WS) * n * 8 + pbase);
                if (sn + 3 * WS < steps) n3 = LOADW((long)(sn + 3 * WS) * n * 8 + pbase);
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
#undef AX
#undef LOADW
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
    // packed_w keeps its n*k/8 uint size: n*k halves in [col][k/8] int2 order, dequantized (weight = nibble-8 times scale).
    const int words = k / 8;
    const dim3 block(128, 4);
    const dim3 grid((n + 127) / 128, (words + 3) / 4);
    pack_w4a16_kernel<<<grid, block, 0, stream>>>(qweight, scales, reinterpret_cast<int2*>(packed_w), n, k, words);
    cudaMemcpyAsync(packed_s, scales, static_cast<std::size_t>(n) * (k / W4_GROUP) * sizeof(__half),
                    cudaMemcpyDeviceToDevice, stream);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const int2* pw = reinterpret_cast<const int2*>(packed_w);
    const int tx = (n + TN - 1) / TN;
    for (int r0 = 0; r0 < m; r0 += BM) {
        const int rows = (m - r0 < BM) ? (m - r0) : BM;
        w4a16_gemm_kernel<<<tx, THREADS, 0, stream>>>(x, pw, y, rows, r0, n, k);
    }
}
