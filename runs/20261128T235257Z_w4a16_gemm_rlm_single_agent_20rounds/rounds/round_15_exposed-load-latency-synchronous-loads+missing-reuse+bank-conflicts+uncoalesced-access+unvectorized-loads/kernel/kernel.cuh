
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
// not `volatile`: ptxas may hoist the independent global weight loads above the mma
__device__ __forceinline__ void mma_16816(float* d, const unsigned int* a, unsigned int b0, unsigned int b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// two packed int4 words -> the two fp16 mma B registers (exact small ints)
__device__ __forceinline__ void w4_decode(uint2 wv, unsigned int bsel, __half2 magic, unsigned int& b0,
                                          unsigned int& b1) {
    const unsigned int q0 = __byte_perm(wv.x, wv.x, bsel);
    const unsigned int q1 = __byte_perm(wv.y, wv.y, bsel);
    unsigned int u0 = (q0 & 0x0000000Fu) | ((q0 >> 4) & 0x000F0000u) | 0x64006400u;
    unsigned int u1 = (q1 & 0x0000000Fu) | ((q1 >> 4) & 0x000F0000u) | 0x64006400u;
    const __half2 h0 = __hsub2(*reinterpret_cast<__half2*>(&u0), magic);   // nibble - 8, exact
    const __half2 h1 = __hsub2(*reinterpret_cast<__half2*>(&u1), magic);
    b0 = *reinterpret_cast<const unsigned int*>(&h0);
    b1 = *reinterpret_cast<const unsigned int*>(&h1);
}

// ---- path A: tiny m. The whole k range of the block's x rows lives in shared memory, so the
// k loop has no barrier and no per-stage staging latency. Weight loads are issued four k16
// chunks ahead so several DRAM reads per warp stay in flight. ----
template <int NR, int WK, int WT, int T>
__device__ __forceinline__ void w4_fullk_body(const __half* __restrict__ x, const unsigned int* __restrict__ pw,
                                              const __half* __restrict__ ps, __half* __restrict__ y,
                                              int m, int n, int k, char* smem) {
    constexpr int BN = 8 * T, TT = T / WT, NWARP = WK * WT, NTHR = NWARP * 32;
    const int KP = k + 8;                                  // padded halves per x row
    __half* sA = reinterpret_cast<__half*>(smem);          // [NR][KP]
    float* red = reinterpret_cast<float*>(sA);             // [WK][WT][TT][32][4], overlaid (x is dead here)

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kw = warp / WT, wt = warp % WT;
    const int gid = lane >> 2, tg = lane & 3;
    const int row0 = blockIdx.y * NR, col0 = blockIdx.x * BN;
    const int kwd = k / 8;

    for (int c = tid; c < NR * kwd; c += NTHR) {           // one coalesced 16 B sweep of x
        const int r = c / kwd, j = c - r * kwd;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (row0 + r < m) v = *reinterpret_cast<const uint4*>(x + (size_t)(row0 + r) * k + j * 8);
        *reinterpret_cast<uint4*>(sA + (size_t)r * KP + j * 8) = v;
    }
    __syncthreads();

    const int ngroups = k / W4_GROUP;
    int wk = WK;
    while (ngroups % wk) wk >>= 1;                          // warp groups that really split k
    const int kspan = k / wk;                               // halves per warp group (mult of 128)
    const int nch = kspan / 16;                             // k16 chunks per warp group
    const int kh0 = (kw % wk) * kspan;
    const int ch0 = kh0 / 16;
    const unsigned int bsel = 0x4440u | ((unsigned int)tg << 8) | (unsigned int)tg;
    const int bcol = col0 + wt * TT * 8 + gid;
    const __half2 magic = __float2half2_rn(1032.0f);

    float gacc[TT][4], acc[TT][4];
#pragma unroll
    for (int t = 0; t < TT; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) { gacc[t][i] = 0.f; acc[t][i] = 0.f; }

    constexpr int PD = 8;                               // chunks per batch = one scale group
    for (int c = 0; c < nch; c += PD) {
        uint2 wv[PD][TT];                               // eight weight chunks in flight
#pragma unroll
        for (int u = 0; u < PD; ++u)
#pragma unroll
            for (int t = 0; t < TT; ++t)
                wv[u][t] = *reinterpret_cast<const uint2*>(pw + (size_t)((ch0 + c + u) * n + bcol + t * 8) * 2);
#pragma unroll
        for (int u = 0; u < PD; ++u) {
            unsigned int afr[4];
            const int kh = kh0 + (c + u) * 16 + 2 * tg;
            if (NR > 8 || gid < NR) {
                const __half* p0 = sA + (size_t)gid * KP + kh;
                afr[0] = *reinterpret_cast<const unsigned int*>(p0);
                afr[2] = *reinterpret_cast<const unsigned int*>(p0 + 8);
                if (NR > 8) {
                    afr[1] = *reinterpret_cast<const unsigned int*>(p0 + 8 * KP);
                    afr[3] = *reinterpret_cast<const unsigned int*>(p0 + 8 * KP + 8);
                } else {
                    afr[1] = 0u;
                    afr[3] = 0u;
                }
            } else {
                afr[0] = afr[1] = afr[2] = afr[3] = 0u;
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                unsigned int b0, b1;
                w4_decode(wv[u][t], bsel, magic, b0, b1);
                mma_16816(gacc[t], afr, b0, b1);
            }
        }
        {                                                   // fold this 128-k group's fp16 scale
            const int g = (kh0 + c * 16) / W4_GROUP;
            const __half* sp = ps + (size_t)g * n + col0 + wt * TT * 8 + 2 * tg;
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float2 s2 = __half22float2(*reinterpret_cast<const __half2*>(sp + t * 8));
                acc[t][0] = fmaf(gacc[t][0], s2.x, acc[t][0]);
                acc[t][1] = fmaf(gacc[t][1], s2.y, acc[t][1]);
                acc[t][2] = fmaf(gacc[t][2], s2.x, acc[t][2]);
                acc[t][3] = fmaf(gacc[t][3], s2.y, acc[t][3]);
                gacc[t][0] = gacc[t][1] = gacc[t][2] = gacc[t][3] = 0.f;
            }
        }
    }

    if (WK > 1) {                                           // publish k-split partials
        __syncthreads();                                    // x tile is dead from here on
#pragma unroll
        for (int t = 0; t < TT; ++t)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                red[((((kw * WT + wt) * TT + t) * 32 + lane) * 4 + i)] = acc[t][i];
        __syncthreads();
    }
    if (kw == 0) {
#pragma unroll
        for (int t = 0; t < TT; ++t)
#pragma unroll
            for (int ri = 0; ri < 2; ++ri) {
                const int rr = row0 + gid + 8 * ri;
                if (rr >= m) continue;
                float s0 = acc[t][2 * ri], s1 = acc[t][2 * ri + 1];
                for (int q = 1; q < wk; ++q) {
                    const int base = ((((q * WT + wt) * TT + t) * 32 + lane) * 4 + 2 * ri);
                    s0 += red[base];
                    s1 += red[base + 1];
                }
                const __half2 v = __floats2half2_rn(s0, s1);
                *reinterpret_cast<unsigned int*>(y + (size_t)rr * n + col0 + (wt * TT + t) * 8 + 2 * tg) =
                    *reinterpret_cast<const unsigned int*>(&v);
            }
    }
}

// ---- path B: staged x tile per k stage (m >= 2) ----
// BM = 16*MT rows of x, BN = 8*T output columns, WK contiguous warp groups splitting k, WT warps
// splitting the n8 tiles. A warp owns all MT 16-row tiles and T/WT n8 tiles of its k slice.
// The k-split partials reuse the x staging memory (dead after the loop), which keeps the block
// footprint small enough for wide (BN=64) tiles.
template <int BK, int MT, int T, int WK, int WT>
__device__ __forceinline__ void w4_reg_body(const __half* __restrict__ x, const unsigned int* __restrict__ pw,
                                            const __half* __restrict__ ps, __half* __restrict__ y,
                                            int m, int n, int k, char* smem) {
    constexpr int BM = 16 * MT, BN = 8 * T;
    constexpr int TT = T / WT;             // n8 tiles per warp
    constexpr int NWARP = WK * WT;
    constexpr int GTHR = WT * 32;          // threads in one k-slice warp group
    constexpr int BKP = BK + 8;            // padded halves per row (16 B aligned)
    constexpr int NCH = BK / 8;            // 16 B chunks per x row per stage
    constexpr int SPLIT = W4_GROUP / BK;   // stages per scale group

    __half* sA = reinterpret_cast<__half*>(smem);                    // [WK][BM][BKP]
    __half* sS = sA + (size_t)WK * BM * BKP;                         // [WK][2][BN] group scales
    float* red = reinterpret_cast<float*>(sA);                       // partials, overlaid on sA

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kw = warp / WT, wt = warp % WT;   // contiguous warp groups per k slice
    const int gid = lane >> 2, tg = lane & 3;
    const int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    const int ngroups = k / W4_GROUP;
    int wk = WK;
    while (ngroups % wk) wk >>= 1;
    const int nstage = (k / BK) / wk;              // k stages per warp group
    const int lid = tid - kw * GTHR;               // thread index inside its warp group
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

    constexpr int PD = 4;                  // weight chunks kept in flight
    uint2 wv[PD][TT];
#pragma unroll
    for (int u = 0; u < PD; ++u)
#pragma unroll
        for (int t = 0; t < TT; ++t)
            wv[u][t] = *reinterpret_cast<const uint2*>(
                pw + (size_t)((sbase * (BK / 16) + u) * n + bcol + t * 8) * 2);

    for (int st = 0; st < nstage; ++st) {
        const int s = sbase + st;
        {   // ---- stage this k block of x (natural k order, matching the register B fragments) ----
            const int k0 = s * BK;
            __half* d = sA + (size_t)kw * BM * BKP;
            for (int c = lid; c < BM * NCH; c += GTHR) {
                const int r = c / NCH, jc = c - r * NCH;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (row0 + r < m) v = *reinterpret_cast<const uint4*>(x + (size_t)(row0 + r) * k + k0 + jc * 8);
                *reinterpret_cast<uint4*>(d + (size_t)r * BKP + jc * 8) = v;
            }
            if ((st % SPLIT) == 0 && lid < BN)
                sS[(size_t)(kw * 2 + ((st / SPLIT) & 1)) * BN + lid] =
                    ps[(size_t)(s / SPLIT) * n + col0 + lid];
        }
        __syncthreads();

        const __half* sAb = sA + (size_t)kw * BM * BKP;
        const int kc0 = s * (BK / 16);
        constexpr int NC = BK / 16;
#pragma unroll
        for (int c8 = 0; c8 < NC; ++c8) {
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
                unsigned int b0, b1;
                w4_decode(wv[c8 & (PD - 1)][t], bsel, magic, b0, b1);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) mma_16816(gacc[mt][t], afr[mt], b0, b1);
            }
            if (c8 + PD < NC) {                 // refill the slot just consumed, PD chunks ahead
#pragma unroll
                for (int t = 0; t < TT; ++t)
                    wv[c8 & (PD - 1)][t] = *reinterpret_cast<const uint2*>(
                        pw + (size_t)((kc0 + c8 + PD) * n + bcol + t * 8) * 2);
            }
        }
        if (st + 1 < nstage) {                  // next stage's first PD chunks, issued before the
#pragma unroll                            // barrier so their latency hides behind it
            for (int u = 0; u < PD; ++u)
#pragma unroll
                for (int t = 0; t < TT; ++t)
                    wv[u][t] = *reinterpret_cast<const uint2*>(
                        pw + (size_t)(((s + 1) * NC + u) * n + bcol + t * 8) * 2);
        }
        if ((st % SPLIT) == SPLIT - 1) {   // ---- fold this group's fp16 scale in fp32 ----
            const __half* sp = sS + (size_t)(kw * 2 + ((st / SPLIT) & 1)) * BN + wt * TT * 8 + 2 * tg;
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
        __syncthreads();   // the x tile may be overwritten only after every warp consumed it
    }

    if (WK > 1) {   // ---- publish the k-split partials (over the now dead x tile) ----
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
}

__global__ void w4a16_gemm_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ pw,
                                  const __half* __restrict__ ps, __half* __restrict__ y,
                                  int m, int n, int k) {
    extern __shared__ char smem[];
    if (m == 1)       w4_fullk_body<1, 4, 2, 4>(x, pw, ps, y, m, n, k, smem);   // one x row, no loop barrier
    else if (m <= 16) w4_reg_body<128, 1, 4, 8, 2>(x, pw, ps, y, m, n, k, smem);  // BM16 BN32, 16 warps
    else              w4_reg_body<128, 2, 8, 4, 4>(x, pw, ps, y, m, n, k, smem);  // BM32 BN64, 16 warps
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y,
                              int m, int n, int k, cudaStream_t stream) {
    if (m == 1) {
        constexpr int NR = 1, WK = 4, WT = 2, T = 4;
        const int xb = NR * (k + 8) * 2;
        const int rb = WK * WT * (T / WT) * 32 * 4 * 4;   // partials overlay the x tile
        const int smem = xb > rb ? xb : rb;
        dim3 grid(n / (8 * T), 1);
        w4a16_gemm_kernel<<<grid, WK * WT * 32, smem, stream>>>(x, packed_w, packed_s, y, m, n, k);
        return;
    }
    int BK, MT, WK, WT, T;
    if (m <= 16)      { BK = 128; MT = 1; WK = 8; WT = 2; T = 4; }
    else              { BK = 128; MT = 2; WK = 4; WT = 4; T = 8; }
    const int BN = 8 * T, NWARP = WK * WT, BM = 16 * MT;
    const int xb = WK * BM * (BK + 8) * 2;
    const int rb = WK * WT * MT * (T / WT) * 32 * 4 * 4;         // partials overlay the x tile
    const int smem = (xb > rb ? xb : rb) + WK * 2 * BN * 2;
    dim3 grid(n / BN, (m + BM - 1) / BM);
    w4a16_gemm_kernel<<<grid, NWARP * 32, smem, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
