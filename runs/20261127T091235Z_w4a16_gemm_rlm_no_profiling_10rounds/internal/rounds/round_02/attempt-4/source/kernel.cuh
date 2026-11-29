// W4A16 GEMM (4-bit weights, FP16 activations, FP16 output). Only this file is editable.
// Round 2 (repaired). Built on the baseline, applying Missing reuse, Unvectorized loads and Exposed load latency:
//  * prepare_w4a16_weights dequantizes the int4 weights once into packed_w as plain 32-bit words: one word per 8 weights
//    of a column (4 dequantized FP16 halves packed low-to-high, k values 8w..8w+7), so packed_w keeps exactly its
//    n*k/8-uint size and the hot kernel never unpacks a nibble.
//  * the hot kernel stages the 16 x 16 x tile once in padded shared memory and reuses it for all 32 output columns of
//    the block across the whole k loop (missing reuse).
//  * each thread accumulates 16 rows x 4 columns in FP32 and four independent weight streams are unrolled/prefetched so
//    the global loads stay in flight while the FMAs run (exposed load latency).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k
constexpr int BM = 16;         // rows of y per block
constexpr int TN = 32;         // output columns per block
constexpr int WS = 8;          // warps along k
constexpr int THREADS = 256;
constexpr int TILEK = 16;      // k elements per shared x tile
constexpr int TX = TILEK + 2;  // padded shared x row length

// 4 halves -> one 32-bit word (half 0 in the low bits).
__device__ __forceinline__ unsigned int pack4h(__half a, __half b, __half c, __half d) {
    return static_cast<unsigned int>(__half_as_ushort(a)) |
           (static_cast<unsigned int>(__half_as_ushort(b)) << 8) |
           (static_cast<unsigned int>(__half_as_ushort(c)) << 16) |
           (static_cast<unsigned int>(__half_as_ushort(d)) << 24);
}

// Repack + dequantize: packed_w[col * (k/8) + w] holds the 8 dequantized weights k = 8w..8w+7 of column col.
__global__ void pack_w4a16_kernel(const unsigned int* __restrict__ qweight, const __half* __restrict__ scales,
                                  unsigned int* __restrict__ pw, int n, int k) {
    const int kwords = k >> 3;
    const int ng = k / W4_GROUP;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int w = blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= n || w >= kwords) return;
    const unsigned int q = qweight[static_cast<std::size_t>(col) * kwords + w];
    const float sca = __half2float(scales[static_cast<std::size_t>(col) * ng + (w >> 4)]);
    __half v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
        v[j] = __float2half_rn(static_cast<float>(static_cast<int>((q >> (4 * j)) & 15u) - 8) * sca);
    unsigned int* dst = pw + static_cast<std::size_t>(col) * kwords + w;
    dst[0] = pack4h(v[0], v[1], v[2], v[3]);
    dst[1] = pack4h(v[4], v[5], v[6], v[7]);
}

__device__ __forceinline__ float4 half4_to_float4(const __half* p) {
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(p));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(p + 2));
    return make_float4(lo.x, lo.y, hi.x, hi.y);
}

__global__ void __launch_bounds__(THREADS) w4a16_gemm_kernel(const __half* __restrict__ x,
                                                             const unsigned int* __restrict__ PW,
                                                             __half* __restrict__ y,
                                                             int nrow, int row0, int n, int k) {
    // [4 pads][BM][TX]: a thread may read the 4 halves of its k-chunk starting at an odd index, so keep copies of the
    // tile shifted by 0..3 halves; only copies reachable from a 16 B aligned base are used (pads 1..3 and 3).
    __shared__ __half sx[4][BM][TX];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int kchunk = warp;              // 4 k-chunk (of 4 values) per warp, shared by all column groups
    const int col = blockIdx.x * TN + (tid & 7) * 4;

    const int kv = (tid >> 4) & 7;        // which 8-value part of the tile this lane stages
    const int kwords = k >> 3;
    const int steps = kwords;             // one weight word = 8 k values

    {   // stage the x tile, 16 B per lane, zero-fill rows past the tile
        const int r = lane & 15;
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

    const int pad = kchunk;               // (kchunk*4) % 4 == 0 -> float2 aligned shared reads
#define AX(r) half4_to_float4(&sx[pad][(r)][kchunk * 4])
#define LOADW(off) half4_to_float4(reinterpret_cast<const __half*>(PW) + (off))

    // column group base: the 4 columns of a group have 2 consecutive words each, so 16 B covers them
    const long pbase = (long)col * kwords * 2;         // halves
    const long stride = (long)WS * n * kwords * 2;     // halves per WS words

    int w = warp;                          // warp handles words w, w+WS, ...
    if (w < steps) {
        float4 w0 = LOADW((long)w * n * kwords * 2 + pbase);
        float4 w1 = make_float4(0.f, 0.f, 0.f, 0.f), w2 = w1, w3 = w1;
        if (w + 3 * WS < steps) {
            w1 = LOADW((long)(w + WS) * n * kwords * 2 + pbase);
            w2 = LOADW((long)(w + 2 * WS) * n * kwords * 2 + pbase);
            w3 = LOADW((long)(w + 3 * WS) * n * kwords * 2 + pbase);
        } else if (w + 2 * WS < steps) {
            w1 = LOADW((long)(w + WS) * n * kwords * 2 + pbase);
            w2 = LOADW((long)(w + 2 * WS) * n * kwords * 2 + pbase);
        } else if (w + WS < steps) {
            w1 = LOADW((long)(w + WS) * n * kwords * 2 + pbase);
        }
        for (; w < steps; w += 4 * WS) {
#pragma unroll
            for (int r = 0; r < BM; ++r) {
                const float4 a = AX(r);
                acc[r].x = fmaf(a.x, w0.x, acc[r].x);
                acc[r].y = fmaf(a.y, w0.y, acc[r].y);
                acc[r].z = fmaf(a.z, w0.z, acc[r].z);
                acc[r].w = fmaf(a.w, w0.w, acc[r].w);
            }
            // issue the next four weight vectors, then consume w1..w3 so the loads overlap the FMAs
            const int sn = w + 4 * WS;
            float4 n0 = make_float4(0.f, 0.f, 0.f, 0.f), n1 = n0, n2 = n0, n3 = n0;
            if (sn < steps) {
                n0 = LOADW((long)sn * n * kwords * 2 + pbase);
                if (sn + WS < steps) n1 = LOADW((long)(sn + WS) * n * kwords * 2 + pbase);
                if (sn + 2 * WS < steps) n2 = LOADW((long)(sn + 2 * WS) * n * kwords * 2 + pbase);
                if (sn + 3 * WS < steps) n3 = LOADW((long)(sn + 3 * WS) * n * kwords * 2 + pbase);
            }
#pragma unroll
            for (int r = 0; r < BM; ++r) {
                const float4 a = AX(r);
                acc[r].x = fmaf(a.x, w1.x, acc[r].x);
                acc[r].y = fmaf(a.y, w1.y, acc[r].y);
                acc[r].z = fmaf(a.z, w1.z, acc[r].z);
                acc[r].w = fmaf(a.w, w1.w, acc[r].w);
            }
#pragma unroll
            for (int r = 0; r < BM; ++r) {
                const float4 a = AX(r);
                acc[r].x = fmaf(a.x, w2.x, acc[r].x);
                acc[r].y = fmaf(a.y, w2.y, acc[r].y);
                acc[r].z = fmaf(a.z, w2.z, acc[r].z);
                acc[r].w = fmaf(a.w, w2.w, acc[r].w);
            }
#pragma unroll
            for (int r = 0; r < BM; ++r) {
                const float4 a = AX(r);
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
        const int c = col;                 // c + 3 < n because n is a multiple of 256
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
    // packed_w keeps its n * k / 8 uint size: same word layout as qweight, but dequantized halves instead of nibbles.
    const int kwords = k / 8;
    const dim3 block(128, 4);
    const dim3 grid((unsigned)((n + 127) / 128), (unsigned)((kwords + 3) / 4));
    pack_w4a16_kernel<<<grid, block, 0, stream>>>(qweight, scales, packed_w, n, k);
    cudaMemcpyAsync(packed_s, scales, static_cast<std::size_t>(n) * (k / W4_GROUP) * sizeof(__half),
                    cudaMemcpyDeviceToDevice, stream);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const int tx = (n + TN - 1) / TN;
    for (int r0 = 0; r0 < m; r0 += BM) {
        const int rows = (m - r0 < BM) ? (m - r0) : BM;
        w4a16_gemm_kernel<<<tx, THREADS, 0, stream>>>(x, packed_w, y, rows, r0, n, k);
    }
}
