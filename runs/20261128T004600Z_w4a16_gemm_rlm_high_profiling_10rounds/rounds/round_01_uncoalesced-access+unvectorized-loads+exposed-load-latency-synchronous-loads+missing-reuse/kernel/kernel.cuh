
// W4A16 GEMM (int4 weights, FP16 activations/scales, FP16 output). Only this file is editable.
//
// Changes vs the seed kernel:
//  * prepare_w4a16_weights repacks the weights to [kTile][word][column] (kTile = 128 = one scale
//    group) and the scales to [kTile][column], so every access of the timed kernel walks the
//    fastest-varying dimension with threadIdx.x: fully coalesced and 16 B / 8 B wide per thread.
//  * nibble -> (nibble - 8) with one PRMT into the mantissa of 2^23 plus one FSUB (no cvt, no
//    branch); the packed word is dequantized once and reused for RP rows, x is converted once and
//    reused for TC columns (register blocking = reuse).
//  * each block covers all m rows (NROWG * RP >= m) so a weight tile is fetched once per column
//    block, and consecutive threads read consecutive columns, so the x tile they share is served
//    by L1/L2 instead of DRAM.
//  * the 128-wide k tile is split over KSPLIT thread slices, so even m = 1 fills the block; the
//    slices are combined once in shared memory at the end.
//  * the next packed word is loaded one iteration ahead (absolute indices, so no out-of-range
//    read), keeping the loads in flight while the current word is consumed.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale == width of one k tile

// (nibble - 8) as float: PRMT drops the nibble into the mantissa of 2^23, one FSUB biases it.
__device__ __forceinline__ float w4_nib_to_float(unsigned int src, unsigned int sel) {
    return __uint_as_float(__byte_perm(src, 0x4B000000u, 0x7440u | sel)) - 8388616.0f;
}

__device__ __forceinline__ float2 w4_u32_to_f2(unsigned int u) {
    union { unsigned int i; __half2 h; } c;
    c.i = u;
    return __half22float2(c.h);
}

__device__ __forceinline__ unsigned int w4_f2_to_u32(float lo, float hi) {
    union { unsigned int i; __half2 h; } c;
    c.h = __floats2half2_rn(lo, hi);
    return c.i;
}

// one packed word row of TC neighbouring columns: TC = 4 -> one uint4, TC = 2 -> one uint2
template <int TC>
struct W4Cols;
template <>
struct W4Cols<2> {
    __device__ __forceinline__ static void load(const unsigned int* base, std::size_t jplane, unsigned int* w) {
        const uint2 v = *(reinterpret_cast<const uint2*>(base) + jplane);
        w[0] = v.x;
        w[1] = v.y;
    }
};
template <>
struct W4Cols<4> {
    __device__ __forceinline__ static void load(const unsigned int* base, std::size_t jplane, unsigned int* w) {
        const uint4 v = *(reinterpret_cast<const uint4*>(base) + jplane);
        w[0] = v.x;
        w[1] = v.y;
        w[2] = v.z;
        w[3] = v.w;
    }
};

// dequantize TC columns of one packed word and accumulate the RP rows of its 8 k values
template <int TC, int RP>
__device__ __forceinline__ void w4_mac(const unsigned int* wcol, const uint4* xv, float* tacc) {
    unsigned int wlo[TC], whi[TC];
#pragma unroll
    for (int t = 0; t < TC; ++t) {
        wlo[t] = wcol[t] & 0x0F0F0F0Fu;
        whi[t] = (wcol[t] >> 4) & 0x0F0F0F0Fu;
    }
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        float fv[TC];
#pragma unroll
        for (int t = 0; t < TC; ++t) fv[t] = w4_nib_to_float((b & 1) ? whi[t] : wlo[t], (unsigned int)(b >> 1));
#pragma unroll
        for (int r = 0; r < RP; ++r) {
            const unsigned int raw = (b & 4) ? ((b & 2) ? xv[r].w : xv[r].z) : ((b & 2) ? xv[r].y : xv[r].x);
            const float2 f2 = w4_u32_to_f2(raw);
            const float xf = (b & 1) ? f2.y : f2.x;
#pragma unroll
            for (int t = 0; t < TC; ++t) tacc[r * TC + t] += xf * fv[t];
        }
    }
}

// ---------------------------------------------------------------- prepare (untimed)

__global__ void w4a16_pack_kernel(const unsigned int* __restrict__ qweight, const __half* __restrict__ scales,
                                  unsigned int* __restrict__ packed_w, __half* __restrict__ packed_s, int n, int k) {
    const int G = k / W4_GROUP;  // scale groups == k tiles
    const int wq = k / 8;        // words per column of qweight
    for (int c = blockIdx.x * blockDim.x + threadIdx.x; c < n; c += gridDim.x * blockDim.x) {
        const unsigned int* src = qweight + (std::size_t)c * wq;
        const __half* ssrc = scales + (std::size_t)c * G;
        for (int g = 0; g < G; ++g) {
#pragma unroll
            for (int j = 0; j < 16; ++j) packed_w[(std::size_t)(g * 16 + j) * n + c] = src[g * 16 + j];
            packed_s[(std::size_t)g * n + c] = ssrc[g];
        }
    }
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int threads = 256;
    int blocks = (n + threads - 1) / threads;
    if (blocks > 4096) blocks = 4096;
    w4a16_pack_kernel<<<blocks, threads, 0, stream>>>(qweight, scales, packed_w, packed_s, n, k);
}

// ---------------------------------------------------------------- main kernel

// TC columns per thread, RP rows per thread, NROWG row groups per block, KSPLIT slices of the 16
// words of a k tile, NCOLG column groups per block.
template <int TC, int RP, int NROWG, int KSPLIT, int NCOLG, int MINB>
__global__ void __launch_bounds__(NCOLG * NROWG * KSPLIT, MINB) w4a16_gemm_kernel(
    const __half* __restrict__ x, const unsigned int* __restrict__ packed_w, const __half* __restrict__ packed_s,
    __half* __restrict__ y, int m, int n, int k) {
    constexpr int NW = 16 / KSPLIT;                  // packed words per thread per k tile
    constexpr int NCT = NCOLG * TC;                  // columns per block
    constexpr int NACC = RP * TC;
    constexpr int VECW = (TC == 4) ? 4 : 2;          // words per vector load

    const int tid = threadIdx.x;
    const int colg = tid % NCOLG;
    const int slice = (tid / NCOLG) % KSPLIT;
    const int rowg = tid / (NCOLG * KSPLIT);

    const int c0 = blockIdx.x * NCT + colg * TC;
    const int r0 = (blockIdx.y * NROWG + rowg) * RP;

    const int G = k / W4_GROUP;
    const int j0 = slice * NW;
    const std::size_t plane = (std::size_t)n / VECW;  // vectors per word row of packed_w
    const unsigned int* wbase = packed_w + c0;
    const __half* xb = x + (std::size_t)r0 * k + 8 * j0;

    float acc[NACC];
#pragma unroll
    for (int i = 0; i < NACC; ++i) acc[i] = 0.0f;

    unsigned int wcur[TC];
    std::size_t woff = (std::size_t)j0 * plane;
    W4Cols<TC>::load(wbase, woff, wcur);

#pragma unroll 1
    for (int g = 0; g < G; ++g) {
        float tacc[NACC];
#pragma unroll
        for (int i = 0; i < NACC; ++i) tacc[i] = 0.0f;
        float sc[TC];
#pragma unroll
        for (int t = 0; t < TC; ++t) sc[t] = __half2float(packed_s[(std::size_t)g * n + c0 + t]);
        const std::size_t gx = (std::size_t)g * W4_GROUP;
#pragma unroll 1
        for (int jj = 0; jj < NW; ++jj) {
            // prefetch: next word of this tile, else the first word of the next tile
            std::size_t nxt;
            if (jj + 1 < NW) nxt = woff + plane;
            else if (g + 1 < G) nxt = (std::size_t)((g + 1) * 16 + j0) * plane;
            else nxt = woff;
            unsigned int wnext[TC];
            W4Cols<TC>::load(wbase, nxt, wnext);

            uint4 xv[RP];
#pragma unroll
            for (int r = 0; r < RP; ++r)
                xv[r] = *reinterpret_cast<const uint4*>(xb + (std::size_t)r * k + gx + 8 * jj);

            w4_mac<TC, RP>(wcur, xv, tacc);

#pragma unroll
            for (int t = 0; t < TC; ++t) wcur[t] = wnext[t];
            woff = nxt;
        }
#pragma unroll
        for (int r = 0; r < RP; ++r)
#pragma unroll
            for (int t = 0; t < TC; ++t) acc[r * TC + t] += sc[t] * tacc[r * TC + t];
    }

    if (KSPLIT > 1) {
        extern __shared__ float red[];
        const int tix = colg + NCOLG * rowg;
        const int stride = NCOLG * NROWG * NACC;
        if (slice > 0) {
#pragma unroll
            for (int i = 0; i < NACC; ++i) red[(slice - 1) * stride + tix * NACC + i] = acc[i];
        }
        __syncthreads();
        if (slice != 0) return;
        for (int s = 1; s < KSPLIT; ++s) {
#pragma unroll
            for (int i = 0; i < NACC; ++i) acc[i] += red[(s - 1) * stride + tix * NACC + i];
        }
    }

#pragma unroll
    for (int r = 0; r < RP; ++r) {
        const int rr = r0 + r;
        if (rr < m) {
            __half* dst = y + (std::size_t)rr * n + c0;
#pragma unroll
            for (int t = 0; t < TC; t += 2)
                *reinterpret_cast<unsigned int*>(dst + t) = w4_f2_to_u32(acc[r * TC + t], acc[r * TC + t + 1]);
        }
    }
}

// ---------------------------------------------------------------- launcher

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    if (m <= 1) {
        // one row: 16 k slices so a block still covers 32 columns; 32 warps per SM
        constexpr int TC = 4, RP = 1, NG = 1, KS = 16, NC = 8, MB = 8;
        const dim3 grid(n / (TC * NC), 1);
        const std::size_t sh = (std::size_t)(KS - 1) * (NC * NG) * (RP * TC) * sizeof(float);
        w4a16_gemm_kernel<TC, RP, NG, KS, NC, MB>
            <<<grid, NC * NG * KS, sh, stream>>>(x, packed_w, packed_s, y, m, n, k);
    } else if (m <= 16) {
        // 32 columns x 16 rows per block, 4 k slices
        constexpr int TC = 2, RP = 4, NG = 4, KS = 8, NC = 16, MB = 2;
        const dim3 grid(n / (TC * NC), (m + RP * NG - 1) / (RP * NG));
        const std::size_t sh = (std::size_t)(KS - 1) * (NC * NG) * (RP * TC) * sizeof(float);
        w4a16_gemm_kernel<TC, RP, NG, KS, NC, MB>
            <<<grid, NC * NG * KS, sh, stream>>>(x, packed_w, packed_s, y, m, n, k);
    } else {
        // 64 columns x 32 rows per block, 2 k slices
        constexpr int TC = 2, RP = 8, NG = 4, KS = 2, NC = 32, MB = 2;
        const dim3 grid(n / (TC * NC), (m + RP * NG - 1) / (RP * NG));
        const std::size_t sh = (std::size_t)(KS - 1) * (NC * NG) * (RP * TC) * sizeof(float);
        w4a16_gemm_kernel<TC, RP, NG, KS, NC, MB>
            <<<grid, NC * NG * KS, sh, stream>>>(x, packed_w, packed_s, y, m, n, k);
    }
}
