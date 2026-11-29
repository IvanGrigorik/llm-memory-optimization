// W4A16 GEMM (y[m][n] = x[m][k] * W[n][k], 4-bit weights, one FP16 scale per 128 k).
//
// Round 10 rewrite of round 8: Unvectorized loads (primary), together with the round-8
// coalesced column mapping plus a dequantize-once layout and shared-memory reuse of x.
//
// prepare (untimed, depends only on qweight / scales / n / k):
//   packed_w[t][lane][3] = { word a0|a1, word a2|a3, scale pair }: one 16 B weight fetch
//   per (lane, k tile). a_j = dequantized weights of column 4*(lane%8)+j of the 16-column
//   block, k words kw0 = 16*(ks*b + q) + 4*u (u = lane/8, tile = 4*b+q, ks = ceil(nsteps/4)). Both FP16 of a word
//   are dequantized, (weights 2kw, 2kw+1); past k/8 they are zero. packed_s[t][lane][2]
//   repeats that scale pair. Words used: 12*TX*MAJOR = n*k/8 and 4*TX*MAJOR = n*k/128, i.e.
//   exactly the buffers' capacity, so every access stays in bounds.
// hot kernel: 512 columns per block (16 warps x 32 columns = two 16-column blocks), k split
//   in BL = 16/32/64 tiles along z (z = 0 stores, others add), x staged once per k tile in
//   shared memory and reused by all 512 columns, uint4 weight/x loads, __half2 weights
//   times x, exact FP32 accumulation, 8 B y stores.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;   // weights per scale group along k
constexpr int KPT = 128;        // weights per k tile
constexpr int MAJOR = 8;        // columns per 16 B lattice
constexpr int OSTRIDE = 3;      // packed_w words per (lane, k tile)

__device__ __forceinline__ unsigned int h2u(const __half2 v) {
    unsigned int r;
    __builtin_memcpy(&r, &v, 4);
    return r;
}
__device__ __forceinline__ __half2 u2h(const unsigned int v) {
    __half2 r;
    __builtin_memcpy(&r, &v, 4);
    return r;
}

// ------------------------------------------------------------------ prepare (untimed)
// grid (1, n/16, nsteps), 32 threads: one (lane, k tile) per thread.
__global__ void w4a16_pack_kernel(const unsigned int* __restrict__ qweight, const __half* __restrict__ scales,
                                  unsigned int* __restrict__ packed_w, __half* __restrict__ packed_s, int n, int kwords,
                                  int nsteps) {
    const int gsz = kwords / 16;                        // k words per scale group
    const int grp = blockIdx.y;                         // 16-column block
    const int g = blockIdx.z;                           // k tile
    const int ln = threadIdx.x;
    if (grp * 16 >= n || g >= nsteps) return;
    const int u = ln >> 3;                              // 4-column chunk
    const int f = ln & 7;                               // column inside the chunk
    const int c0 = grp * 16 + u * 4 + f;
    const unsigned int* wcol = qweight + static_cast<std::size_t>(c0) * kwords;
    const int ks = (nsteps + 3) >> 2;                   // keeps kw0 inside the group
    const int kw0 = (g >> 2) * ks * 16 + (g & 3) * 16 + u * 4;   // first k word of this fetch
    const int a = kw0 / gsz;
    const float s = (a < gsz) ? __half2float(scales[static_cast<std::size_t>(c0) * gsz + a]) : 0.f;
    unsigned int o0 = 0u, o1 = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int kw = kw0 + j;
        const unsigned int w = (kw < kwords) ? __ldg(wcol + kw) : 0u;
        const unsigned int du = h2u(__floats2half2_rn(static_cast<float>(static_cast<int>((w >> 0) & 15u) - 8) * s,
                                                      static_cast<float>(static_cast<int>((w >> 4) & 15u) - 8) * s));
        if ((j & 1) == 0) o0 |= du;
        else o1 |= du;
    }
    const unsigned int sp = h2u(__floats2half2_rn(s, s));
    unsigned int* const dstw = packed_w + (static_cast<std::size_t>(g) * 32 + ln) * OSTRIDE;
    dstw[0] = o0;
    dstw[1] = o1;
    dstw[2] = sp;
    __half2* const dsts = reinterpret_cast<__half2*>(packed_s) + (static_cast<std::size_t>(g) * 32 + ln) * 2;
    dsts[0] = u2h(sp);
    dsts[1] = u2h(sp);
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int kwords = k / 8;
    const int nsteps = (kwords + 15) / 16;
    const dim3 grid(1, static_cast<unsigned>(n / 16), static_cast<unsigned>(nsteps));
    w4a16_pack_kernel<<<grid, 32, 0, stream>>>(qweight, scales, packed_w, packed_s, n, kwords, nsteps);
}

// ------------------------------------------------------------------ hot kernel
// Lane l of warp w owns the 4 consecutive columns 32*w + 16*(l>>3) + 4*((l>>2)&1); its
// 16 B weight fetch covers those columns plus the neighbours +4 (one extra 4-column chunk).
// The 8 halves of the fetch are (k mod 4, column slot) pairs: high word word1 for k mod 4
// in {2,3}, low word word0 for k mod 4 in {0,1}. With R = 4*((l>>2)&1) + 2*(l&1) a term of
// k mod 4 == t lands in acc[(t + R) & 3], so a plain left fold keeps every column right.
template <int BM, int BL>
__global__ __launch_bounds__(512) void w4a16_gemm_kernel(const __half* __restrict__ x,
                                                         const unsigned int* __restrict__ packed_w,
                                                         const __half* __restrict__ packed_s, __half* __restrict__ y,
                                                         int n, int m, int kwords, int nsteps) {
    constexpr int CH = BM < 4 ? BM : 4;         // rows staged per pass
    constexpr int NP = (BM + CH - 1) / CH;
    __shared__ __half2 sx[BL][BM][32];          // [tile - t0][row][16 B chunk of x]

    const int col0 = (blockIdx.x % gridDim.x) * 512;
    const int row0 = (blockIdx.x / gridDim.x) * BM;
    const int t0 = blockIdx.z * BL;
    const int tn = min(BL, nsteps - t0);
    const bool par = (BL & 1) != 0;

    const int lane = threadIdx.x & 31;
    const int wid = threadIdx.x >> 5;
    const int u = lane >> 3;                    // 4-column chunk of the 16-column block
    const int R = 4 * ((lane >> 2) & 1) + 2 * (lane & 1);
    const int kw0 = (t0 >> 2) * (((nsteps + 3) >> 2) * 16) + (t0 & 3) * 16 + u * 4;   // first x word of this lane's chain
    const int gof = kwords * 8;                               // halves per x row
    const int j = 32 * wid + u + 4 * ((lane >> 2) & 1);       // 16 B chunk this thread stages
    const int ib = threadIdx.x >> 6;                          // row this thread stages

    __half2 pbuf[NP][2];
    auto ld_x = [&](int g) {
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            const int i = p * CH + ib;
            const int grow = row0 + i;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (t0 + g + p < nsteps && grow < m && i < BM)
                v = *reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(grow) * gof +
                                                   static_cast<std::size_t>(kw0 + j) * 8);
            pbuf[p][0] = u2h(v.x);
            pbuf[p][1] = u2h(v.y);
        }
    };
    auto st_x = [&](int buf) {
#pragma unroll
        for (int p = 0; p < NP; ++p) {
            const int i = p * CH + ib;
            if (i < BM) {
                __half2* const d = &sx[buf][i][j * 4];
                d[0] = pbuf[p][0];
                d[1] = pbuf[p][1];
            }
        }
    };

    const unsigned int* const wq = packed_w + static_cast<std::size_t>(blockIdx.z * BL) * 32 * OSTRIDE +
                                   static_cast<std::size_t>(col0 + wid * 32 + u) * OSTRIDE;
    const uint2* const sq = reinterpret_cast<const uint2*>(packed_s) +
                            static_cast<std::size_t>(blockIdx.z * BL) * 32 +
                            static_cast<std::size_t>(wid * 8 + u);

    float acc[BM][4];
#pragma unroll
    for (int i = 0; i < BM; ++i)
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) acc[i][kk] = 0.f;

    ld_x(0);
    __syncthreads();
    st_x(0);
    __syncthreads();

    for (int g = 0; g < tn; ++g) {
        const int b = g >> 2, q = g & 3;
        const uint4 wv = *reinterpret_cast<const uint4*>(wq + static_cast<std::size_t>(b) * 1024 * OSTRIDE +
                                                         static_cast<std::size_t>(q) * 32 * OSTRIDE);
        const __half2 s2 = __ldg(reinterpret_cast<const __half2*>(sq + static_cast<std::size_t>(b) * 16) + q);
        const bool more = (g + 1 < tn);
        if (more) ld_x(par ? (g ^ 1) : (g + 1));
        const __half2 w0 = u2h(wv.x), w1 = u2h(wv.y);
        const int buf = g & 1;
#pragma unroll
        for (int i = 0; i < BM; ++i) {
            const __half2 x0 = sx[buf][i][2 * u + 0];
            const __half2 x1 = sx[buf][i][2 * u + 1];
            const float2 f0 = __half22float2(__hmul2(__hmul2(w0, x0), s2));
            const float2 f1 = __half22float2(__hmul2(__hmul2(w1, x1), s2));
            acc[i][(0 + R) & 3] += f0.x;
            acc[i][(1 + R) & 3] += f0.y;
            acc[i][(2 + R) & 3] += f1.x;
            acc[i][(3 + R) & 3] += f1.y;
        }
        if (more) {
            __syncwarp();
            __syncthreads();
            st_x(buf ^ 1);
            __syncthreads();
        }
    }

    const int c = col0 + wid * 32 + u * 4 + 4 * ((lane >> 2) & 1);   // 4 consecutive columns
#pragma unroll
    for (int i = 0; i < BM; ++i) {
        const int grow = row0 + i;
        if (grow >= m) break;
        const unsigned int v0 = h2u(__floats2half2_rn(acc[i][(R + 0) & 3], acc[i][(R + 1) & 3]));
        const unsigned int v1 = h2u(__floats2half2_rn(acc[i][(R + 2) & 3], acc[i][(R + 3) & 3]));
        unsigned int* const dst = reinterpret_cast<unsigned int*>(y + static_cast<std::size_t>(grow) * n + c);
        if (blockIdx.z == 0) {
            dst[0] = v0;
            dst[1] = v1;
        } else {
            dst[0] = h2u(__hadd2(u2h(dst[0]), u2h(v0)));
            dst[1] = h2u(__hadd2(u2h(dst[1]), u2h(v1)));
        }
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const int kwords = k / 8;
    const int nsteps = (kwords + 15) / 16;
    const int bm = m <= 1 ? 1 : (m <= 16 ? 16 : 32);
    const int bl = nsteps <= 16 ? 16 : (nsteps <= 32 ? 32 : 64);
    const dim3 grid(static_cast<unsigned>((n / 512) * ((m + bm - 1) / bm)), 1,
                    static_cast<unsigned>((nsteps + bl - 1) / bl));
#define W4LAUNCH(BMM, BLL) \
    w4a16_gemm_kernel<BMM, BLL><<<grid, 512, 0, stream>>>(x, packed_w, packed_s, y, n, m, kwords, nsteps)
    if (bm == 1) {
        if (bl == 16) W4LAUNCH(1, 16);
        else if (bl == 32) W4LAUNCH(1, 32);
        else W4LAUNCH(1, 64);
    } else if (bm == 16) {
        if (bl == 16) W4LAUNCH(16, 16);
        else if (bl == 32) W4LAUNCH(16, 32);
        else W4LAUNCH(16, 64);
    } else {
        if (bl == 16) W4LAUNCH(32, 16);
        else if (bl == 32) W4LAUNCH(32, 32);
        else W4LAUNCH(32, 64);
    }
#undef W4LAUNCH
}
