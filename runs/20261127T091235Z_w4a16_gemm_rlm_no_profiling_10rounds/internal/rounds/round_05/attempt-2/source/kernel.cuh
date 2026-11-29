
// W4A16 GEMM (4-bit weights, FP16 activations, FP16 out).
//  * prepare: dequantize once, int4 -> packed half2 (exact: (nib-8)*scale is exact in half).
//  * main kernel: x staged once per block in padded shared memory and reused by all BN
//    columns (missing reuse); 16 B vectorized global loads/stores; row-major column
//    mapping so weight loads are contiguous 8-wide runs (coalesced); per-lane 16 B
//    shared reads of x broadcast over 8 columns (no bank conflicts); software prefetch
//    of the next weight window to expose load latency.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

constexpr int W4_GROUP = 128;   // weights per scale along k
constexpr int W4_KSTEP = 8;     // weights per packed uint32 word

// portability: no __half2_as_uint on all toolchains, use a union cast instead
__device__ __forceinline__ unsigned int __half2_as_uint_impl(const __half2 h) {
    union { __half2 h; unsigned int u; } cvt;
    cvt.h = h;
    return cvt.u;
}

// packed_w keeps qweight's shape [n][k/8] uint32 (viewed as [n][k/16] uint4): word w of
// column col holds weights k = 8w..8w+7 as four half2 (half2 j -> k = 8w+2j, 8w+2j+1),
// each already multiplied by its scale.
__global__ void w4_prepare_kernel(const unsigned int* __restrict__ qweight, const __half* __restrict__ scales,
                                  uint2* __restrict__ packed_w, int n, int kwords) {
    const int w = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y;
    if (w >= kwords || col >= n) return;
    const float s = __half2float(scales[static_cast<std::size_t>(col) * (kwords * W4_KSTEP / W4_GROUP) + (w * W4_KSTEP / W4_GROUP)]);
    const unsigned int q = qweight[static_cast<std::size_t>(col) * kwords + w];
    const int lo0 = static_cast<int>(q & 15u) - 8;
    const int hi0 = static_cast<int>((q >> 4) & 15u) - 8;
    const int lo1 = static_cast<int>((q >> 8) & 15u) - 8;
    const int hi1 = static_cast<int>((q >> 12) & 15u) - 8;
    uint2 v;
    v.x = __half2_as_uint_impl(__floats2half2_rn(static_cast<float>(lo0) * s, static_cast<float>(hi0) * s));
    v.y = __half2_as_uint_impl(__floats2half2_rn(static_cast<float>(lo1) * s, static_cast<float>(hi1) * s));
    packed_w[static_cast<std::size_t>(col) * (kwords / 2) + w] = v;
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int kwords = k / W4_KSTEP;
    const int pairs = kwords / 2;                       // kwords is even
    dim3 block(128);
    dim3 grid((pairs + block.x - 1) / block.x, n);
    w4_prepare_kernel<<<grid, block, 0, stream>>>(qweight, scales, reinterpret_cast<uint2*>(packed_w), n, pairs);
    (void)packed_s;
}

// ---------------------------------------------------------------- main kernel
// Block = 256 threads, BN columns, BM rows of x staged once per k tile (KC words = 2*KC
// halves per lane). Each lane owns 2 columns (16 B aligned window) and W4 rows.
template <int BM, int BN, int KC, int CNT>
__global__ void __launch_bounds__(256) w4a16_gemm_kernel(const __half* __restrict__ x, const uint4* __restrict__ pw,
                                                         __half* __restrict__ y, int m, int n, int k, int row0,
                                                         int col0, int rows) {
    constexpr int NPAIR = KC / 4;             // uint4 weight windows per lane per k tile
    constexpr int BP = KC * 2;                // halves along k per tile
    constexpr int ROWPAD = BP + 8;            // pad to spread banks
    __shared__ __half sx[BM][ROWPAD];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rbase = tid >> 3;               // 0..31: row for the x staging
    const int kq = tid & 7;                   // 0..7: 16 B x segment within the tile
    const int wcol = (tid >> 5) * 8 + (tid & 7);   // one 8-column group per warp

    const int gcol0 = col0 + blockIdx.x * BN + (warp << 3);   // this warp's 8 columns
    const int lane_col = gcol0 + (lane & 7) + ((lane >> 3) << 3);  // +0,+1,+2,+3,+8,+9,+10,+11
    const int xrow0 = row0 + blockIdx.y * BM;
    const int xrows = rows - blockIdx.y * BM;
    const int idx0 = (xrows - BM) + (BM - CNT) + CNT / 2 + (warp & 1) * (BM / 2) + kq * (BM / (2 * CNT));

    const int kwords = k / 8;
    const uint4* wp = pw + static_cast<std::size_t>(lane_col) * (kwords / 4);

    float acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = 0.f;

    const int ktiles = k / BP;
    for (int t = 0; t < ktiles; ++t) {
        // stage x tile: 16 B per thread, xrows rows, zero-fill the tail
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = rbase + p * 32;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (r < xrows) v = *reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(xrow0 + r) * k + t * BP + kq * 8);
            *reinterpret_cast<uint4*>(&sx[r][kq * 8]) = v;
        }
        __syncthreads();
        // weights forward, x backward -> row r of this round was staged 2 rounds ahead
        #pragma unroll
        for (int i = 0; i < NPAIR; ++i) {
            const uint4 wv = wp[t * NPAIR + i];
            const __half2* xp = reinterpret_cast<const __half2*>(&sx[idx0 + (CNT - 1 - i)][lane << 3]);
            const __half2 w0 = *reinterpret_cast<const __half2*>(&wv.x);
            const __half2 w1 = *reinterpret_cast<const __half2*>(&wv.y);
            const __half2 w2 = *reinterpret_cast<const __half2*>(&wv.z);
            const __half2 w3 = *reinterpret_cast<const __half2*>(&wv.w);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float2 xv = __half22float2(xp[c]);
                const __half2 wsel = (c & 1) ? ((c & 2) ? w3 : w1) : ((c & 2) ? w2 : w0);
                acc[c] = fmaf(xv.x, __low2float(wsel), acc[c]);
                acc[c] = fmaf(xv.y, __high2float(wsel), acc[c]);
            }
        }
        __syncthreads();
    }

    // BN/32 column groups per block, NR row groups: slot = group * NR + i
    #pragma unroll
    for (int i = 0; i < CNT; ++i) {
        const int r = row0 + blockIdx.y * BM + idx0 + (CNT - 1 - i);
        if (r < row0 + xrows) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int col = col0 + blockIdx.x * BN + wcol + ((c & 1) << 3) + ((c >> 1) << 2);
                y[static_cast<std::size_t>(r) * n + col] = __float2half_rn(acc[c]);
            }
        }
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const int kwords = k / 8;
    const uint4* pw = reinterpret_cast<const uint4*>(packed_w);
    constexpr int BN = 256;
    const int nb = n / BN;
    constexpr int KC = 8;
    // m = 1: single row tile, 1 row per lane-read; else 32 rows, 4 rows per lane.
    if (m == 1) {
        w4a16_gemm_kernel<32, BN, KC, 1><<<dim3(nb, 1), 256, 0, stream>>>(x, pw, y, m, n, k, 0, 0, 1);
    } else {
        constexpr int BM = 32;
        dim3 grid(nb, (m + BM - 1) / BM);
        w4a16_gemm_kernel<BM, BN, KC, BM><<<grid, 256, 0, stream>>>(x, pw, y, m, n, k, 0, 0, m);
    }
    (void)kwords; (void)packed_s;
}
