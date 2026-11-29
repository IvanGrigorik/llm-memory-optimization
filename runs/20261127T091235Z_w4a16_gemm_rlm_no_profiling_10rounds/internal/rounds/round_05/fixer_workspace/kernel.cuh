// W4A16 GEMM (4-bit weights, FP16 activations, FP16 output). Only this file changes.
//  * prepare: dequantized once, int4 -> packed half2 ((nib-8)*scale is exact in FP16), stored in
//    qweight's own layout: uint32 word w of column c holds k = 8w..8w+7 as four half2.
//  * main kernel (missing reuse, exposed load latency, uncoalesced access):
//    - the x row tile (BM x BP halves) is staged once per k tile with 16 B loads in padded shared
//      memory and reused by all BN columns of the block;
//    - weights are read as 16 B uint4 windows (2 columns x 8 halves) with consecutive lanes on
//      consecutive columns, so each warp issues one contiguous 256 B run;
//    - warp wid covers rows 4g..4g+3 (g = wid>>1) and 32 columns (wid&1)*32..+31; lane l reads the
//      16 B x window of row 4g+((l>>2)&3), quarter l&3, and owns columns wl = (wid&1)*32 + (l>>4)*2
//      and wl+1 (16 B aligned uint4 window); four k rounds per tile -> 16 accumulators;
//    - rows are read in reverse order (weight stream forward), so a row is consumed up to 3 rounds
//      after it was staged: the uint4 load is overlapped by the earlier rounds' math, and the row
//      padding keeps the shared reads conflict free.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

constexpr int W4_GROUP = 128;   // weights per scale along k
constexpr int W4_KSTEP = 8;     // weights per packed uint32 word

// __half2_as_uint is not available on every toolkit: union cast instead
__device__ __forceinline__ unsigned int w4_h2_as_u(const __half2 h) {
    union { __half2 h; unsigned int u; } cvt;
    cvt.h = h;
    return cvt.u;
}

__global__ void w4_prepare_kernel(const unsigned int* __restrict__ qweight, const __half* __restrict__ scales,
                                  uint2* __restrict__ packed_w, int n, int pairs) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;   // 2-word slot along k
    const int col = blockIdx.y;
    if (idx >= pairs || col >= n) return;
    const int groups = (2 * pairs) * W4_KSTEP / W4_GROUP;
    const float s = __half2float(scales[static_cast<std::size_t>(col) * groups + (2 * idx * W4_KSTEP / W4_GROUP)]);
    const unsigned int* q = qweight + static_cast<std::size_t>(col) * (2 * pairs) + 2 * idx;
    const unsigned int q0 = q[0], q1 = q[1];
    uint2* out = packed_w + static_cast<std::size_t>(col) * pairs + idx;
    uint2 v;
    v.x = w4_h2_as_u(__floats2half2_rn(static_cast<float>(static_cast<int>(q0 & 15u) - 8) * s,
                                       static_cast<float>(static_cast<int>((q0 >> 4) & 15u) - 8) * s));
    v.y = w4_h2_as_u(__floats2half2_rn(static_cast<float>(static_cast<int>((q0 >> 8) & 15u) - 8) * s,
                                       static_cast<float>(static_cast<int>((q0 >> 12) & 15u) - 8) * s));
    out[0] = v;
    v.x = w4_h2_as_u(__floats2half2_rn(static_cast<float>(static_cast<int>(q1 & 15u) - 8) * s,
                                       static_cast<float>(static_cast<int>((q1 >> 4) & 15u) - 8) * s));
    v.y = w4_h2_as_u(__floats2half2_rn(static_cast<float>(static_cast<int>((q1 >> 8) & 15u) - 8) * s,
                                       static_cast<float>(static_cast<int>((q1 >> 12) & 15u) - 8) * s));
    out[pairs] = v;
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int pairs = k / 16;                 // uint2 slots per column (2 words each)
    dim3 block(128);
    dim3 grid((pairs + block.x - 1) / block.x, n);
    w4_prepare_kernel<<<grid, block, 0, stream>>>(qweight, scales, reinterpret_cast<uint2*>(packed_w), n, pairs);
    (void)packed_s;
}

// ---------------------------------------------------------------- main kernel
// BM = 16 rows of x per block, BN = 256 columns, KC = 8 words (16 halves) per k tile.
// 256 threads, 8 warps; warp wid covers rows 4*(wid>>1)..+3 and columns (wid&1)*4 (+2).
template <int BM, int BN, int KC>
__global__ void __launch_bounds__(256) w4a16_gemm_kernel(const __half* __restrict__ x, const uint4* __restrict__ pw,
                                                         __half* __restrict__ y, int m, int n, int k, int row0,
                                                         int col0, int rows) {
    constexpr int NPAIR = KC / 4;             // uint4 weight windows per lane per k tile
    constexpr int BP = KC * 2;                // halves along k per tile
    constexpr int ROWPAD = BP + 8;            // padding for the shared reads
    __shared__ __half sx[BM][ROWPAD];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int g = wid >> 1;                   // row group of 4
    const int c2 = (lane >> 4) << 1;          // column pair inside the warp half
    const int rq = (lane >> 2) & 3;           // 16 B quarter-tile slot -> one row per round
    const int cs = lane & 3;                  // quarter-tile column pointer
    const int c8 = tid >> 3;                  // staged row (0..15, 2 rows per pass)
    const int kq = tid & 7;                   // staged 16 B segment

    const int xrow0 = row0 + blockIdx.y * BM;
    const int xrows = rows - blockIdx.y * BM;

    // rows/columns per lane: lane reads rows idx0..idx0+3 and owns the 8 columns
    // gcol + {0,1,2,3,8,9,10,11} of them; idx0 keeps idx0+3 inside the staged tile for the tail
    const int idx0 = (xrows - BM) + (BM - 4) + (wid >> 1) + rq * 4;
    // columns per lane: (wid&1)*32 + (lane>>4)*2 and +1, a 16 B aligned uint4 window
    const int wl = c2 + ((lane >> 4) << 1);
    const int gcol = col0 + blockIdx.x * BN + (wid & 1) * 32 + wl;
    const uint4* wp = pw + static_cast<std::size_t>(gcol) * ((k / 8) / 4);

    float acc[4][4];
    #pragma unroll
    for (int s = 0; s < 4; ++s)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[s][j] = 0.f;

    const int ktiles = k / BP;
    for (int t = 0; t < ktiles; ++t) {
        // stage 16 rows of x: 16 B per thread, 4 rows per pass
        #pragma unroll
        for (int p = 0; p < (BM / 16); ++p) {
            const int r = c8 + p * 32;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (r < xrows) v = *reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(xrow0 + r) * k + t * BP + kq * 8);
            *reinterpret_cast<uint4*>(&sx[r][kq * 8]) = v;
        }
        __syncthreads();
        // weights forward, rows backward: round i reads the row staged in round 3-i
        #pragma unroll
        for (int i = 0; i < NPAIR; ++i) {
            const uint4 wv = wp[t * NPAIR + i];
            const __half2* xp = reinterpret_cast<const __half2*>(&sx[idx0 + i][cs << 3]);
            const __half2 w0 = *reinterpret_cast<const __half2*>(&wv.x);
            const __half2 w1 = *reinterpret_cast<const __half2*>(&wv.y);
            const __half2 w2 = *reinterpret_cast<const __half2*>(&wv.z);
            const __half2 w3 = *reinterpret_cast<const __half2*>(&wv.w);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float2 xv = __half22float2(xp[c]);
                const __half2 wsel = (c & 1) ? ((c & 2) ? w3 : w1) : ((c & 2) ? w2 : w0);
                acc[i][c] = fmaf(xv.x, __low2float(wsel), acc[i][c]);
                acc[i][c] = fmaf(xv.y, __high2float(wsel), acc[i][c]);
            }
        }
        __syncthreads();
    }

    // every lane owns 8 columns of BM/4 rows: 4 accumulator groups (k chunk + 2 column offsets)
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int r = row0 + blockIdx.y * BM + idx0 + s;
        if (r < row0 + xrows && r < row0 + m && r >= row0) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = gcol + ((c & 1) << 3) + ((c >> 1) << 2);
                y[static_cast<std::size_t>(r) * n + col] = __float2half_rn(acc[s][c]);
            }
        }
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const uint4* pw = reinterpret_cast<const uint4*>(packed_w);
    constexpr int BN = 256;
    constexpr int KC = 8;
    const int nb = n / BN;
    // m = 1: single row tile; else 16 rows of x per block, tail rows masked by the store.
    if (m == 1) {
        w4a16_gemm_kernel<16, BN, KC><<<dim3(nb, 1), 256, 0, stream>>>(x, pw, y, m, n, k, 0, 0, 1);
    } else {
        constexpr int BM = 16;
        dim3 grid(nb, (m + BM - 1) / BM);
        w4a16_gemm_kernel<BM, BN, KC><<<grid, 256, 0, stream>>>(x, pw, y, m, n, k, 0, 0, m);
    }
    (void)packed_s;
}
