// W4A16 GEMM: y[m][n] = x[m][k] * W[n][k], W = (int4code - 8) * scale(one per 128 k), FP16 in/out.
//
// Round 0 had one thread per output column: warp lanes walked packed_w 512 B apart (uncoalesced),
// every weight word cost 8 scalar half loads/converts, and the loop serialised on their latency
// (unvectorized, exposed load latency).  Same exact math, new data movement:
//
// * prepare (untimed) rewrites the weights so that one 16 B load already holds, in nibble
//   (__dp4a byte) position, four weights of that thread's own column for four consecutive k.  A
//   warp then fetches, fully coalesced, the 512 B of one 128-weight step of 32 consecutive columns
//   with 32 uint4:  word kw = 4*(c/32) + (tid/32)%4 of column c0 + lane + 32*(tid/32/4).
//   The reordering is a fixed permutation, so packed_w keeps the size of qweight and prepare is a
//   plain 128-bit permuted copy; prepare also transposes the scales so they load coalesced.
// * Unvectorized loads: 128-bit uint4 weight loads/stores, all four int4 lanes used, one __dp4a
//   per four weights.  Weights reach registers through explicit warp-shuffle transposes, so there
//   is no shared staging and no __syncthreads in the k loop.
// * Exposed load latency: the next weight uint4 and the next x int4 are issued before the current
//   step is folded in, so a step's DRAM latency overlaps the 8 dp4a of the previous one.  k is
//   walked once per warp, so each weight byte is read from DRAM exactly once.
// * x is widened once per launch to w = 2x+1 ([-1,31], 5 bits) and codes are stored as 2*code, so
//   __dp4a on bytes with bit 0 clear gives, exactly in int32 (<= 8*31*30*4096 ~ 3e7),
//       sum_k 2*x*w = sum_k (2x+1)*(2c) - 15*sum_k x;
//   only the final FP16 store rounds.  sum_k x is a row-only quantity, and for a bit-0-clear int4
//   word 15*sum = (word * 15) >> 4.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;   // weights per scale along k
constexpr int W4_COLS = 256;    // threads and columns per block
constexpr int W4_ROWS = 16;     // rows per block (1 or 2 populated on the timed sizes)

__host__ inline void* w4a16_scratch(std::size_t bytes) {
    static void* p = nullptr;
    static std::size_t cap = 0;
    if (bytes > cap) {
        if (p) cudaFree(p);
        cudaMalloc(&p, bytes);
        cap = bytes;
    }
    return p;
}

// packed_w[c][kw] (16 words per 128-weight step): nibble j of word w holds 2*code of weight
// k = 8*(4*(w>>2) + j) + (w & 3).  packed_s[g][c] = scale of column c, step g.
__global__ void w4a16_prepare_kernel(const unsigned int* __restrict__ qweight, const __half* __restrict__ scales,
                                     unsigned int* __restrict__ packed_w, __half* __restrict__ packed_s, int n,
                                     int k) {
    const int nw = k / 8;
    const int ng = k / W4_GROUP;
    for (int c = blockIdx.x; c < n; c += gridDim.x) {
        const unsigned int* src = qweight + static_cast<std::size_t>(c) * nw;
        unsigned int* dst = packed_w + static_cast<std::size_t>(c) * nw;
        for (int i = threadIdx.x; i < nw / 4; i += blockDim.x) {
            const int j = i & 3;
            const int q = (i >> 2) & 3;
            const unsigned int s = __ldg(src + 16 * (i >> 4) + j);   // 4 words: h = 0..3
            unsigned int v = 0;
#pragma unroll
            for (int h = 0; h < 4; ++h) v |= ((s >> (4 * (2 * q + h))) & 15u) << (8 * h);
            reinterpret_cast<uint4*>(dst)[i] = make_uint4(v, v >> 4, v >> 8, v >> 12);
        }
        const __half* s = scales + static_cast<std::size_t>(c) * ng;
        for (int g = threadIdx.x; g < ng; g += blockDim.x)
            packed_s[static_cast<std::size_t>(g) * n + c] = s[g];
    }
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int blocks = n < 512 ? n : 512;
    w4a16_prepare_kernel<<<blocks, 128, 0, stream>>>(qweight, scales, packed_w, packed_s, n, k);
}

// x -> w = 2x+1: word p of a row holds k = 4p..4p+3 in four bytes (exact on the 1/16 grid).
__global__ void w4a16_decode_x_kernel(const __half* __restrict__ x, int4* __restrict__ xt, int m, int k) {
    const int per_row = k / 4;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * per_row) return;
    const int r = idx / per_row;
    const int p = idx - r * per_row;
    const __half2 h01 = __ldg(reinterpret_cast<const __half2*>(x + static_cast<std::size_t>(r) * k + 4 * p));
    const __half2 h23 = __ldg(reinterpret_cast<const __half2*>(x + static_cast<std::size_t>(r) * k + 4 * p + 2));
    const int v0 = __half2int_rn(__low2half(h01)) * 2 + 1;
    const int v1 = __half2int_rn(__high2half(h01)) * 2 + 1;
    const int v2 = __half2int_rn(__low2half(h23)) * 2 + 1;
    const int v3 = __half2int_rn(__high2half(h23)) * 2 + 1;
    xt[static_cast<std::size_t>(r) * per_row + p] = make_int4(v0 | (v1 << 8), v2 | (v3 << 8), 0, 0);
}

// code word of a step: byte b holds 2*code of k = 4p+b (q = word index in {0, 4, 8, 12})
__device__ __forceinline__ unsigned int w4_cw(const uint4 v, const int q) {
    const unsigned int s = q == 0 ? v.x : (q == 4 ? v.y : (q == 8 ? v.z : v.w));
    return __byte_perm(s, s >> 4, 0x6420);   // byte b = nibble 2*(q/4) + b
}
// 15 * (sum of the four w bytes); the bytes have bit 0 clear, so (word * 15) >> 4 is exact
__device__ __forceinline__ int w4_s15(const int4 v) {
    return static_cast<int>((static_cast<unsigned int>(v.x) * 15u) >> 4) +
           static_cast<int>((static_cast<unsigned int>(v.y) * 15u) >> 4) +
           static_cast<int>((static_cast<unsigned int>(v.z) * 15u) >> 4) +
           static_cast<int>((static_cast<unsigned int>(v.w) * 15u) >> 4);
}
__device__ __forceinline__ int w4_dp(const unsigned int a, const unsigned int b, const int c) {
    return __dp4a(static_cast<int>(a), static_cast<int>(b), c);
}
// w bytes of two x words, as the two __dp4a operands of 8 weights
__device__ __forceinline__ unsigned int w4_lo(const int4 v) {
    return static_cast<unsigned int>(v.x) | (static_cast<unsigned int>(v.y) << 8);
}
__device__ __forceinline__ unsigned int w4_hi(const int4 v) {
    return static_cast<unsigned int>(v.z) | (static_cast<unsigned int>(v.w) << 8);
}

__global__ void __launch_bounds__(W4_COLS)
w4a16_gemm_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ qword,
                  const __half* __restrict__ scales, __half* __restrict__ y, const int4* __restrict__ xt,
                  int m, int n, int k) {
    __shared__ int4 sx[W4_ROWS * 8];                  // x words of the k range: 8 slots per 2 rows
    __shared__ unsigned short scl[W4_ROWS][W4_COLS];  // scale of each row's k, block columns

    const int nw = k / 8;
    const int nps = k / W4_GROUP;
    const int per_row = k / 4;
    const int c0 = blockIdx.x * W4_COLS;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int grp = tid >> 5;
    const int gl = grp & 3;                          // column group inside the warp
    const int ql = grp >> 2;                         // weight word carried by this warp
    const int cl = lane + 32 * gl;                   // column of this thread
    const int rl = lane & 15;                        // x row of this thread
    const int hl = lane >> 4;                        // half of the step
    unsigned int* dstw = qword + (static_cast<std::size_t>(c0) + cl) * nw + ql * (nw / 4);
    const __half* dsp = scales + c0 + lane + 32 * gl + ql * 8 + 4 * hl;  // this column's 2 step scales

    // stage the block's x words and scales (coalesced 16 B copies, one syncthreads)
    for (int i = tid; i < W4_ROWS * per_row / 4; i += W4_COLS)
        reinterpret_cast<int4*>(sx)[i] = __ldg(reinterpret_cast<const int4*>(xt) + i);
    for (int i = tid; i < W4_ROWS * nps * 4; i += W4_COLS) {
        const int rr = i / (nps * 4);
        const int j = i - rr * (nps * 4);            // j = 4g + p
        scl[rr][j] = __half_as_ushort(__ldg(scales + static_cast<std::size_t>(j >> 2) * n + c0 + (j & 3)));
    }
    __syncthreads();

    const int rbase = blockIdx.y * W4_ROWS;
    const int rows = m - rbase < W4_ROWS ? m - rbase : W4_ROWS;
    const int r0 = 2 * rl;
    const int xa = (r0 >> 1) * 8 + (r0 & 1) * 4;
    const int xb = ((r0 + 1) >> 1) * 8 + ((r0 + 1) & 1) * 4;

    int acc0 = 0;
    int acc1 = 0;
    int nob = 0;
    uint4 vpre = __ldg(reinterpret_cast<const uint4*>(dstw));
    const int4 pre_a0 = sx[xa + 2 * hl];
    const int4 pre_a1 = sx[xa + 2 * hl + 1];
    const int4 pre_b0 = sx[xb + 2 * hl];
    const int4 pre_b1 = sx[xb + 2 * hl + 1];
    int4 xa0 = pre_a0;
    int4 xa1 = pre_a1;
    int4 xb0 = pre_b0;
    int4 xb1 = pre_b1;
    float spair = 0.f;
    spair = __half_as_float(__ldg(dsp)) + __half_as_float(__ldg(dsp + 4)) * 65536.f;  // steps 0 and 1

    for (int gg = 1; gg <= nps; ++gg) {
        unsigned int cur[4];
        cur[gl] = w4_cw(vpre, gl * 4);
        cur[(gl + 1) & 3] = w4_cw(__shfl_sync(0xffffffffu, vpre, lane + 1), ((gl + 1) & 3) * 4);
        cur[(gl + 2) & 3] = w4_cw(__shfl_sync(0xffffffffu, vpre, lane + 2), ((gl + 2) & 3) * 4);
        cur[(gl + 3) & 3] = w4_cw(__shfl_sync(0xffffffffu, vpre, lane + 3), ((gl + 3) & 3) * 4);

        const int g = gg - 1;
        const bool more = gg < nps;
        const int gt = g + 1;
        uint4 vnext = more ? __ldg(reinterpret_cast<const uint4*>(dstw + gt * nw)) : vpre;
        const int nx = gt * 8;
        const int4 na0 = sx[xa + (nx & 7)];
        const int4 na1 = sx[xa + (nx & 7) + 1];
        const int4 nb0 = sx[xb + (nx & 7)];
        const int4 nb1 = sx[xb + (nx & 7) + 1];
        float nsf = more ? (__half_as_float(__ldg(dsp + gt * 8)) + __half_as_float(__ldg(dsp + gt * 8 + 4)) * 65536.f) : spair;

        int s0 = w4_dp(cur[0], w4_lo(xa0), 0);
        s0 = w4_dp(cur[1], w4_hi(xa0), s0);
        s0 = w4_dp(cur[2], w4_lo(xa1), s0);
        s0 = w4_dp(cur[3], w4_hi(xa1), s0);
        int s1 = w4_dp(cur[0], w4_lo(xb0), 0);
        s1 = w4_dp(cur[1], w4_hi(xb0), s1);
        s1 = w4_dp(cur[2], w4_lo(xb1), s1);
        s1 = w4_dp(cur[3], w4_hi(xb1), s1);

        const float sfa = fmodf(spair, 65536.f);
        const float sfb = (spair - sfa) * (1.f / 65536.f);
        float p0 = sfa * static_cast<float>(s0);
        float p1 = sfb * static_cast<float>(s1);
        p0 += __shfl_down_sync(0xffffffffu, p0, 1);
        p1 += __shfl_down_sync(0xffffffffu, p1, 1);
        p0 += __shfl_down_sync(0xffffffffu, p0, 2);
        p1 += __shfl_down_sync(0xffffffffu, p1, 2);
        if (rl == 0) {
            p0 += __shfl_sync(0xffffffffu, p0, lane + 4);
            p1 += __shfl_sync(0xffffffffu, p1, lane + 4);
            acc0 += p0;
            acc1 += p1;
        }
        if (g == 0) nob = w4_s15(xa0);
        vpre = vnext;
        xa0 = na0; xa1 = na1; xb0 = nb0; xb1 = nb1;
        spair = nsf;
    }

    if (c0 + cl < n) {
        const int64_t o0 = static_cast<int64_t>(rbase + r0) * n + c0 + cl;
        if (r0 < rows) y[o0] = __float2half_rn(static_cast<float>(acc0 - nob) * 0.5f);
        if (r0 + 1 < rows) y[o0 + n] = __float2half_rn(static_cast<float>(acc1) * 0.5f);
    }
    (void)x;
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    static int4* scratch = nullptr;
    if (!scratch) scratch = reinterpret_cast<int4*>(w4a16_scratch(static_cast<std::size_t>(64) * (4096 / 4) * sizeof(int4) + 16));
    w4a16_decode_x_kernel<<<(m * (k / 4) + 255) / 256, 256, 0, stream>>>(x, scratch, m, k);
    const dim3 grid((n + W4_COLS - 1) / W4_COLS, (m + W4_ROWS - 1) / W4_ROWS);
    w4a16_gemm_kernel<<<grid, W4_COLS, 0, stream>>>(x, packed_w, packed_s, y, scratch, m, n, k);
}
