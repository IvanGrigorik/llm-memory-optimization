
// W4A16 GEMM on tensor cores: int4 weights are dequantized straight into the mma
// B-fragment registers, so the weights never touch shared memory. Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

constexpr int W4_GROUP = 128;  // weights per scale along k

// ---------------------------------------------------------------- prepare ----
// Repack so a warp reads 32 neighbouring output columns of one k-word contiguously and the
// two words a lane needs are one aligned 8 B load:
//   packed_w[(kc*n + c)*2 + j] = qweight[c*(k/8) + 2*kc + j]   (k16 chunk major, pair interleaved)
//   packed_s[(k/128)*n + c]    = scales[c*(k/128) + g]         (group major)
__global__ void w4_repack_kernel(const unsigned int* __restrict__ qw, unsigned int* __restrict__ pw,
                                 const __half* __restrict__ sc, __half* __restrict__ ps,
                                 int n, int kw, int kg) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * kw) {
        int c = idx / kw, w = idx - c * kw;
        pw[(size_t)((w >> 1) * n + c) * 2 + (w & 1)] = qw[idx];
    }
    if (idx < n * kg) {
        int c = idx / kg, g = idx - c * kg;
        ps[(size_t)g * n + c] = sc[idx];
    }
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int kw = k / 8, kg = k / W4_GROUP;
    const int total = n * kw;
    const int threads = 256;
    w4_repack_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(qweight, packed_w, scales, packed_s, n,
                                                                             kw, kg);
}

// ------------------------------------------------------------- main kernel ---
__device__ __forceinline__ void mma_16816(float* d, const unsigned int* a, unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// BM = 16*MT rows of x, BN = 8*T output columns, WK contiguous warp groups splitting k, WT warps
// splitting the n8 tiles. A warp owns all MT 16-row tiles and T/WT n8 tiles of its k slice.
// DB: 1 = double-buffered x tile so the next k block streams in during the current product.
template <int MT, int T, int WK, int WT, int DB>
__device__ __forceinline__ void w4_reg_body(const __half* __restrict__ x, const unsigned int* __restrict__ pw,
                                            const __half* __restrict__ ps, __half* __restrict__ y,
                                            int m, int n, int k, char* smem) {
    constexpr int BM = 16 * MT, BN = 8 * T;
    constexpr int TT = T / WT;             // n8 tiles per warp
    constexpr int NWARP = WK * WT;
    constexpr int GTHR = WT * 32;          // threads in one k-slice warp group
    constexpr int BK = 64;                 // k per shared x stage
    constexpr int BKP = BK + 8;            // padded halves per row (16 B aligned, few bank conflicts)
    constexpr int NCH = BK / 8;            // 16 B chunks per x row per stage
    constexpr int SPLIT = W4_GROUP / BK;   // stages per scale group
    constexpr int NB = DB ? 2 : 1;         // x tile buffers per k slice

    __half* sA = reinterpret_cast<__half*>(smem);                      // [WK][NB][BM][BKP]
    __half* sS = sA + (size_t)WK * NB * BM * BKP;                       // [WK][BN] group scales
    float* red = reinterpret_cast<float*>(sS + (size_t)WK * BN);        // [WK][WT][MT][TT][32][4] partials

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kw = warp / WT, wt = warp % WT;   // contiguous warp groups per k slice
    const int gid = lane >> 2, tg = lane & 3;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    const int ngroups = k / W4_GROUP;
    const int wk = (WK < ngroups) ? WK : ngroups;  // warps that really split k
    const int nstage = (k / BK) / wk;              // k stages per warp group
    const int lid = tid - kw * GTHR;               // thread index inside its warp group
    // B fragment: byte tg of a word holds nibbles 2tg,2tg+1 -> one PRMT + shift/LOP3 + exact HSUB2
    const unsigned int bsel = 0x4440u | ((unsigned int)tg << 8) | (unsigned int)tg;
    const int bcol = col0 + wt * TT * 8 + gid;
    const __half2 magic = __float2half2_rn(1032.0f);
    const int sbase = (kw % wk) * nstage;          // this warp group's first k stage

    float gacc[MT][TT][4], acc[MT][TT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int t = 0; t < TT; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i) { gacc[mt][t][i] = 0.f; acc[mt][t][i] = 0.f; }

    // ---- load one k block of x (natural k order, matching the register B fragments) ----
#define W4_STAGE(st, buf)                                                                        \
    {                                                                                            \
        const int k0 = (sbase + (st)) * BK;                                                       \
        __half* d = sA + (size_t)(kw * NB + (buf)) * BM * BKP;                                     \
        for (int c = lid; c < BM * NCH; c += GTHR) {                                               \
            const int r = c / NCH, jc = c - r * NCH;                                              \
            uint4 v = make_uint4(0, 0, 0, 0);                                                      \
            if (row0 + r < m) v = *reinterpret_cast<const uint4*>(x + (size_t)(row0 + r) * k + k0 + jc * 8); \
            *reinterpret_cast<uint4*>(d + (size_t)r * BKP + jc * 8) = v;                            \
        }                                                                                          \
        if (((st) % SPLIT) == 0 && lid < BN) sS[kw * BN + lid] = ps[(size_t)((sbase + (st)) / SPLIT) * n + col0 + lid]; \
    }
#define W4_SCALES(st)                                                                             \
    if (((st) % SPLIT) == 0 && lid < BN) sS[kw * BN + lid] = ps[(size_t)((sbase + (st)) / SPLIT) * n + col0 + lid];

    if (DB) {
        W4_STAGE(0, 0)
        __syncthreads();
    }
    for (int st = 0; st < nstage; ++st) {
        const int s = sbase + st;
        if (DB) {
            if (st + 1 < nstage) W4_STAGE(st + 1, (st + 1) & 1)   // streams in during the product
        } else {
            __syncthreads();
            W4_STAGE(st, 0)
            __syncthreads();
        }
        const __half* sAb = sA + (size_t)(kw * NB + (DB ? (st & 1) : 0)) * BM * BKP;
#pragma unroll
        for (int c8 = 0; c8 < BK / 16; ++c8) {   // 4 k16 chunks
            const int kc = s * (BK / 16) + c8;
            unsigned int afr[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const __half* p0 = sAb + (size_t)(mt * 16 + gid) * BKP + c8 * 16 + 2 * tg;
                const __half* p1 = p0 + 8 * BKP;
                afr[mt][0] = *reinterpret_cast<const unsigned int*>(p0);
                afr[mt][1] = *reinterpret_cast<const unsigned int*>(p1);
                afr[mt][2] = *reinterpret_cast<const unsigned int*>(p0 + 8);
                afr[mt][3] = *reinterpret_cast<const unsigned int*>(p1 + 8);
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const uint2 wv = *reinterpret_cast<const uint2*>(pw + (size_t)(kc * n + bcol + t * 8) * 2);
                const unsigned int q0 = __byte_perm(wv.x, wv.x, bsel);
                const unsigned int q1 = __byte_perm(wv.y, wv.y, bsel);
                unsigned int u0 = (q0 & 0x0000000Fu) | ((q0 >> 4) & 0x000F0000u) | 0x64006400u;
                unsigned int u1 = (q1 & 0x0000000Fu) | ((q1 >> 4) & 0x000F0000u) | 0x64006400u;
                const __half2 h0 = __hsub2(*reinterpret_cast<__half2*>(&u0), magic);  // nibble - 8, exact
                const __half2 h1 = __hsub2(*reinterpret_cast<__half2*>(&u1), magic);
                const unsigned int b0 = *reinterpret_cast<const unsigned int*>(&h0);
                const unsigned int b1 = *reinterpret_cast<const unsigned int*>(&h1);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) mma_16816(gacc[mt][t], afr[mt], b0, b1);
            }
        }
        if ((st % SPLIT) == SPLIT - 1) {   // ---- fold this group's fp16 scale in fp32 ----
            const __half* sp = sS + kw * BN + wt * TT * 8 + 2 * tg;
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float2 s2 = __half22float2(*reinterpret_cast<const __half2*>(sp + t * 8));
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    acc[mt][t][0] = fmaf(gacc[mt][t][0], s2.x, acc[mt][t][0]);
                    acc[mt][t][1] = fmaf(gacc[mt][t][1], s2.y, acc[mt][t][1]);
                    acc[mt][t][2] = fmaf(gacc[mt][t][2], s2.x, acc[mt][t][2]);
                    acc[mt][t][3] = fmaf(gacc[mt][t][3], s2.y, acc[mt][t][3]);
                    gacc[mt][t][0] = gacc[mt][t][1] = gacc[mt][t][2] = gacc[mt][t][3] = 0.f;
                }
            }
        }
        __syncthreads();   // x tile reuse is safe only after every warp finished the product
    }
#undef W4_STAGE

    if (WK > 1) {   // ---- publish the k-split partials ----
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int t = 0; t < TT; ++t)
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    red[((((kw * WT + wt) * MT + mt) * TT + t) * 32 + lane) * 4 + i] = acc[mt][t][i];
        __syncthreads();
    }
    if (kw == 0) {   // ---- combine the k-split partials and store ----
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int t = 0; t < TT; ++t)
#pragma unroll
                for (int ri = 0; ri < 2; ++ri) {
                    const int rr = row0 + mt * 16 + gid + 8 * ri;
                    if (rr >= m) continue;
                    float s0 = acc[mt][t][2 * ri], s1 = acc[mt][t][2 * ri + 1];
                    for (int q = 1; q < wk; ++q) {
                        const int base = ((((q * WT + wt) * MT + mt) * TT + t) * 32 + lane) * 4 + 2 * ri;
                        s0 += red[base];
                        s1 += red[base + 1];
                    }
                    const __half2 v = __floats2half2_rn(s0, s1);
                    *reinterpret_cast<unsigned int*>(y + (size_t)rr * n + col0 + (wt * TT + t) * 8 + 2 * tg) =
                        *reinterpret_cast<const unsigned int*>(&v);
                }
    }
#undef W4_SCALES
}

__global__ void w4a16_gemm_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ pw,
                                  const __half* __restrict__ ps, __half* __restrict__ y,
                                  int m, int n, int k) {
    extern __shared__ char smem[];
    if (m <= 16)      w4_reg_body<1, 4, 4, 2, 1>(x, pw, ps, y, m, n, k, smem);  // BM16, 8 warps, k split 4, double buffer
    else if (m <= 32) w4_reg_body<2, 8, 2, 4, 0>(x, pw, ps, y, m, n, k, smem);  // BM32, 8 warps, k split 2
    else              w4_reg_body<4, 8, 1, 4, 0>(x, pw, ps, y, m, n, k, smem);  // BM64, 4 warps, 2 n8 tiles each
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y,
                              int m, int n, int k, cudaStream_t stream) {
    int MT, T, WK, WT, DB;
    if (m <= 16)      { MT = 1; T = 4; WK = 4; WT = 2; DB = 1; }
    else if (m <= 32) { MT = 2; T = 8; WK = 2; WT = 4; DB = 0; }
    else              { MT = 4; T = 8; WK = 1; WT = 4; DB = 0; }
    const int BN = 8 * T, NWARP = WK * WT, BM = 16 * MT, NB = DB ? 2 : 1;
    const int smem = WK * NB * BM * 72 * 2 + WK * BN * 2 + WK * WT * MT * (T / WT) * 32 * 4 * 4;
    dim3 grid(n / BN, (m + BM - 1) / BM);
    w4a16_gemm_kernel<<<grid, NWARP * 32, smem, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
