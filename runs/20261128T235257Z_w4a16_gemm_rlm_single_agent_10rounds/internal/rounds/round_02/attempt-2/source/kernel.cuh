
// W4A16 GEMM with m16n8k16 tensor cores. Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

constexpr int W4_GROUP = 128;  // weights per scale along k

// ---------------------------------------------------------------- prepare ----
// Repack so a warp reads 32 neighbouring output columns of one k-word contiguously:
//   packed_w[(k/8)*n + c]   = qweight[c*(k/8) + w]    (word-major)
//   packed_s[(k/128)*n + c] = scales[c*(k/128) + g]   (group-major)
__global__ void w4_repack_kernel(const unsigned int* __restrict__ qw, unsigned int* __restrict__ pw,
                                 const __half* __restrict__ sc, __half* __restrict__ ps,
                                 int n, int kw, int kg) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * kw) {
        int c = idx / kw, w = idx - c * kw;
        pw[(size_t)w * n + c] = qw[idx];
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
// Two packed bytes -> half2 holding (nibble + 1024), exactly representable; one exact
// hsub2 then gives the small integers (nibble - 8).
__device__ __forceinline__ unsigned int w4_nib2u(unsigned int v, unsigned int sel) {
    unsigned int t = __byte_perm(v, 0x64646464u, sel);
    __half2 h = *reinterpret_cast<__half2*>(&t);
    __half2 r = __hsub2(h, __float2half2_rn(1032.0f));
    return *reinterpret_cast<unsigned int*>(&r);
}

__device__ __forceinline__ void mma_16816(float* d, unsigned int a0, unsigned int a1, unsigned int a2,
                                          unsigned int a3, unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// BM rows of x, BN output columns, BK k per stage, WN warps along n, NSTAGE shared buffers.
template <int BM, int BN, int BK, int WN, int NSTAGE>
__device__ __forceinline__ void w4_mma_body(const __half* __restrict__ x, const unsigned int* __restrict__ pw,
                                            const __half* __restrict__ ps, __half* __restrict__ y,
                                            int m, int n, int k, char* smem) {
    constexpr int BKP = BK + 8;          // halves per tile row: 36 half2 -> column step 2 covers all banks
    constexpr int WMR = BM / 16;         // 16-row m tiles per block
    constexpr int NW = WMR * WN;         // warps per block
    constexpr int NT = NW * 32;
    constexpr int NCW = BN / WN;         // columns per warp
    constexpr int NT8 = NCW / 8;         // 8-wide n tiles per warp
    constexpr int NWPT = BN * BK / 8 / NT;  // packed words per thread per stage
    constexpr int NCH = BK / 8;             // 16 B chunks per x row per stage
    constexpr int NAPT = BM * NCH / NT;     // x chunks per thread per stage
    constexpr int SPLIT = W4_GROUP / BK;    // k stages per scale group
    static_assert(NWPT == 2, "layout expects 2 packed words per thread");
    static_assert(NAPT >= 1, "layout expects at least one x chunk per thread");

    __half* sA = reinterpret_cast<__half*>(smem);        // [NSTAGE][BM][BKP]
    __half* sB = sA + (size_t)NSTAGE * BM * BKP;         // [NSTAGE][BN][BKP]
    __half* sS = sB + (size_t)NSTAGE * BN * BKP;         // [2][BN] scales, group-parity buffered

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp % WMR;
    const int wn = warp / WMR;
    const int gid = lane >> 2, tg = lane & 3;
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;
    const int S = k / BK;

    const int a_r = tid / NCH, a_j = tid % NCH;   // this thread's first x chunk
    const int w_jw = (2 * tid) / BN, w_c = (2 * tid) % BN;
    const int nxt = NSTAGE - 1;                   // stages prefetched in the prologue

    float acc[NT8][4], gacc[NT8][4];
#pragma unroll
    for (int t = 0; t < NT8; ++t)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[t][i] = 0.f;

    uint4 rA[2][NAPT];
    uint2 rW[2];

#define W4_LOADA(s, R)                                                                          \
    {                                                                                           \
        const int k0 = (s) * BK;                                                                \
        _Pragma("unroll") for (int i = 0; i < NAPT; ++i) {                                       \
            const int c = tid + i * NT;                                                         \
            const int r = c / NCH, jc = c % NCH;                                                \
            uint4 v = make_uint4(0, 0, 0, 0);                                                    \
            if (row0 + r < m) v = *reinterpret_cast<const uint4*>(x + (size_t)(row0 + r) * k + k0 + jc * 8); \
            R[i] = v;                                                                            \
        }                                                                                        \
    }
#define W4_STOREA(s, R)                                                                          \
    {                                                                                            \
        __half* d = sA + (size_t)((s) % NSTAGE) * BM * BKP;                                       \
        _Pragma("unroll") for (int i = 0; i < NAPT; ++i) {                                        \
            const int c = tid + i * NT;                                                           \
            const int r = c / NCH, jc = c % NCH;                                                  \
            *reinterpret_cast<uint4*>(d + (size_t)r * BKP + jc * 8) = R[i];                        \
        }                                                                                          \
    }
#define W4_LOADW(s, R)                                                                           \
    {                                                                                            \
        const int kw0 = (s) * (BK / 8);                                                            \
        R = *reinterpret_cast<const uint2*>(pw + (size_t)(kw0 + w_jw) * n + col0 + w_c);            \
    }
#define W4_STOREW(s, R)                                                                            \
    {                                                                                              \
        __half* d = sB + (size_t)((s) % NSTAGE) * BN * BKP + (size_t)w_c * BKP + w_jw * 8;           \
        uint4 v0, v1;                                                                               \
        {                                                                                           \
            const unsigned int lo = R.x & 0x0F0F0F0Fu, hi = (R.x >> 4) & 0x0F0F0F0Fu;               \
            v0.x = w4_nib2u(lo, 0x4140u); v0.y = w4_nib2u(hi, 0x4140u);                              \
            v0.z = w4_nib2u(lo, 0x4342u); v0.w = w4_nib2u(hi, 0x4342u);                              \
        }                                                                                           \
        {                                                                                           \
            const unsigned int lo = R.y & 0x0F0F0F0Fu, hi = (R.y >> 4) & 0x0F0F0F0Fu;               \
            v1.x = w4_nib2u(lo, 0x4140u); v1.y = w4_nib2u(hi, 0x4140u);                              \
            v1.z = w4_nib2u(lo, 0x4342u); v1.w = w4_nib2u(hi, 0x4342u);                              \
        }                                                                                           \
        *reinterpret_cast<uint4*>(d) = v0;                                                           \
        *reinterpret_cast<uint4*>(d + BKP) = v1;                                                     \
    }
#define W4_SCALE(s)                                                                                \
    if (tid < BN) {                                                                                \
        const int g = ((s) * BK) / W4_GROUP;                                                        \
        sS[(size_t)(g & 1) * BN + tid] = ps[(size_t)g * n + col0 + tid];                             \
    }

    // ---- prologue ----
#pragma unroll
    for (int p = 0; p < nxt; ++p) {
        if (p < S) {
            W4_LOADA(p, rA[p & 1]);
            W4_LOADW(p, rW[p & 1]);
            W4_STOREA(p, rA[p & 1]);
            W4_STOREW(p, rW[p & 1]);
            W4_SCALE(p);
        }
    }
    if (nxt < S) {
        W4_LOADA(nxt, rA[nxt & 1]);
        W4_LOADW(nxt, rW[nxt & 1]);
    }
    __syncthreads();

    for (int s = 0; s < S; ++s) {
        const int pn = s + NSTAGE;      // stage to prefetch into registers now
        const int pc = s + NSTAGE - 1;  // stage in registers, to be staged after compute
        if (pn < S) {
            W4_LOADA(pn, rA[pn & 1]);
            W4_LOADW(pn, rW[pn & 1]);
        }
        // ---- compute stage s ----
        const __half* sAb = sA + (size_t)(s % NSTAGE) * BM * BKP;
        const __half* sBb = sB + (size_t)(s % NSTAGE) * BN * BKP;
        if ((s % SPLIT) == 0) {
#pragma unroll
            for (int t = 0; t < NT8; ++t)
#pragma unroll
                for (int i = 0; i < 4; ++i) gacc[t][i] = 0.f;
        }
        const __half* arow = sAb + (size_t)(wm * 16 + gid) * BKP + tg * 2;
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {
            const int ko = kk * 16;
            const unsigned int a0 = *reinterpret_cast<const unsigned int*>(arow + ko);
            const unsigned int a1 = *reinterpret_cast<const unsigned int*>(arow + 8 * BKP + ko);
            const unsigned int a2 = *reinterpret_cast<const unsigned int*>(arow + ko + 8);
            const unsigned int a3 = *reinterpret_cast<const unsigned int*>(arow + 8 * BKP + ko + 8);
#pragma unroll
            for (int t = 0; t < NT8; ++t) {
                const __half* bp = sBb + (size_t)(wn * NCW + t * 8 + gid) * BKP + tg * 2 + ko;
                const unsigned int b0 = *reinterpret_cast<const unsigned int*>(bp);
                const unsigned int b1 = *reinterpret_cast<const unsigned int*>(bp + 8);
                mma_16816(gacc[t], a0, a1, a2, a3, b0, b1);
            }
        }
        // ---- fold the group scale in fp32 (d0,d2 -> col tg*2 ; d1,d3 -> col tg*2+1) ----
        if ((s % SPLIT) == SPLIT - 1) {
            const __half* sp = sS + (size_t)(((s * BK) / W4_GROUP) & 1) * BN + wn * NCW + tg * 2;
#pragma unroll
            for (int t = 0; t < NT8; ++t) {
                const float2 s2 = __half22float2(*reinterpret_cast<const __half2*>(sp + t * 8));
                acc[t][0] = fmaf(gacc[t][0], s2.x, acc[t][0]);
                acc[t][1] = fmaf(gacc[t][1], s2.y, acc[t][1]);
                acc[t][2] = fmaf(gacc[t][2], s2.x, acc[t][2]);
                acc[t][3] = fmaf(gacc[t][3], s2.y, acc[t][3]);
            }
        }
        // ---- stage the prefetched tile ----
        if (pc < S) {
            W4_STOREA(pc, rA[pc & 1]);
            W4_STOREW(pc, rW[pc & 1]);
            if ((pc % SPLIT) == 0) { W4_SCALE(pc); }
        }
        __syncthreads();
    }

    // ---- store: each lane owns 2 adjacent columns of rows gid and gid+8 per n8 tile ----
    const int r_lo = row0 + wm * 16 + gid;
    const int c_lo = col0 + wn * NCW + tg * 2;
#pragma unroll
    for (int t = 0; t < NT8; ++t) {
        const int c = c_lo + t * 8;
        if (r_lo < m) {
            __half2 v = __floats2half2_rn(acc[t][0], acc[t][1]);
            *reinterpret_cast<unsigned int*>(y + (size_t)r_lo * n + c) = *reinterpret_cast<unsigned int*>(&v);
        }
        if (r_lo + 8 < m) {
            __half2 v = __floats2half2_rn(acc[t][2], acc[t][3]);
            *reinterpret_cast<unsigned int*>(y + (size_t)(r_lo + 8) * n + c) = *reinterpret_cast<unsigned int*>(&v);
        }
    }
#undef W4_LOADA
#undef W4_STOREA
#undef W4_LOADW
#undef W4_STOREW
#undef W4_SCALE
}

__global__ void w4a16_gemm_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ pw,
                                  const __half* __restrict__ ps, __half* __restrict__ y,
                                  int m, int n, int k) {
    extern __shared__ char smem[];
    if (m <= 16)      w4_mma_body<16, 32, 64, 4, 3>(x, pw, ps, y, m, n, k, smem);
    else if (m <= 32) w4_mma_body<32, 32, 64, 2, 3>(x, pw, ps, y, m, n, k, smem);
    else              w4_mma_body<64, 64, 64, 2, 2>(x, pw, ps, y, m, n, k, smem);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y,
                              int m, int n, int k, cudaStream_t stream) {
    int BM, BN, nt, smem;
    if (m <= 16)      { BM = 16; BN = 32; nt = 128; smem = (3 * 16 * 72 + 3 * 32 * 72 + 64) * 2; }
    else if (m <= 32) { BM = 32; BN = 32; nt = 128; smem = (3 * 32 * 72 + 3 * 32 * 72 + 64) * 2; }
    else              { BM = 64; BN = 64; nt = 256; smem = (2 * 64 * 72 + 2 * 64 * 72 + 64) * 2; }
    dim3 grid(n / BN, (m + BM - 1) / BM);
    w4a16_gemm_kernel<<<grid, nt, smem, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
