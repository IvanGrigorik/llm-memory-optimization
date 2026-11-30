// W4A16 GEMM for m=64, n=11008, k=4096 (FP16 x, int4 weights, one FP16 scale per 128 k).
// Only this file is editable.
//
// Round 16 (from round 15).  Two changes, both pure instruction scheduling / indexing:
//  (1) the 8 deq_pair of sub-batch s+1 are issued inside the mma phase of sub-batch s, so the
//      ALU pipe and the tensor pipe are fed in the same instruction window (round 15 emitted all
//      8 dequant ops and then all 4 mma, so every warp hit the ALU pipe in the same phase and
//      math_pipe_throttle was the top stall).  Two named scalar sets p0..p7 / q0..q7 alternate,
//      so nothing is dynamically indexed and no register moves are needed.  The weight LDS.128
//      lookahead stays one sub-batch deep (issued at s, consumed by the dequant at s+1) and each
//      LDSM is still issued exactly once.
//  (2) the 256-k pair loop is unrolled 2x: a pair at an even index always reads weight stages
//      0/1 and refills stages 2/3, the odd one reads 2/3 and refills 0/1, and the three x stage
//      offsets rotate by name (xA/xB/xC), so every stage select and stage modulo disappears.
// Unchanged: k order, mma operands and order, deq_pair, the fmaf(sx, G, acc) folds and their
// positions, the packed_w/packed_s layouts, the tiling, the staging, cp_wait<0>, one commit per
// pair, one __syncthreads per pair, okW predication and the epilogue.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k

namespace w4g {

constexpr int BM      = 32;                 // rows per block
constexpr int CT      = 160;                // columns per block (10 column groups x 16)
constexpr int NTHREAD = 640;                // 20 warps = 2 row groups x 10 column groups
constexpr int WT      = 16;                 // columns per warp (2 weight tiles)
constexpr int XS      = 264;                // padded shared row stride (halves), 256 k per stage
constexpr int XSTG    = 3;                  // x stages (256 k each)
constexpr int XSB     = BM * XS * 2;        // 16896 bytes per x stage
constexpr int XBYTES  = XSTG * XSB;         // 50688 bytes of staged x
constexpr int KBUF    = 256;                // k halves per x stage
constexpr int TC      = 8;                  // columns per weight tile
constexpr int TB      = 512;                // bytes of one chunk of one weight tile
constexpr int NTB     = CT / TC;            // 20 weight tiles (= weight slots) per block
constexpr int WSB     = NTB * TB;           // 10240 bytes per weight stage
constexpr int WSTG    = 4;                  // weight stages (block-shared, 20 slots each)
constexpr int WSMEM   = WSTG * WSB;         // 40960 bytes
constexpr int DYN     = XBYTES + WSMEM;     // 91648 bytes of dynamic shared memory

// ---------------------------------------------------------------- repack (untimed)

// One thread per (t2, gr) of one (tile, 128-k group): 32 threads write 512 contiguous bytes.
__global__ void repack_w_kernel(const unsigned int* __restrict__ qweight, unsigned int* __restrict__ packed_w,
                                int nw, int ntiles) {
    const int ti = blockIdx.x;              // 8-column tile
    const int gg = blockIdx.y;              // 128-k group
    const int t2 = threadIdx.x >> 3;        // k-step pair (k16 steps 2*t2, 2*t2+1)
    const int gr = threadIdx.x & 7;         // column inside the tile
    // words for k16 steps 2*t2 and 2*t2+1 are 4 consecutive uint32 of this column
    const uint4 src = *reinterpret_cast<const uint4*>(qweight + (std::size_t)(ti * 8 + gr) * nw + gg * 16 + 4 * t2);
    const unsigned int v[4] = {src.x, src.y, src.z, src.w};
    unsigned int o[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        unsigned int r = 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned int sh = (i & 1) ? (16u + 4u * (unsigned int)(i >> 1)) : (4u * (unsigned int)(i >> 1));
            r |= ((v[k] >> (4 * i)) & 15u) << sh;
        }
        o[k] = r;
    }
    reinterpret_cast<uint4*>(packed_w)[(std::size_t)(gg * ntiles + ti) * 32 + t2 * 8 + gr] =
        make_uint4(o[0], o[1], o[2], o[3]);
}

__global__ void repack_s_kernel(const __half* __restrict__ scales, __half* __restrict__ packed_s, int n, int ng) {
    const int c  = blockIdx.y;
    const int gg = blockIdx.x * blockDim.x + threadIdx.x;
    if (gg >= ng) return;
    packed_s[(std::size_t)gg * n + c] = scales[(std::size_t)c * ng + gg];
}

// ---------------------------------------------------------------- ptx helpers

__device__ __forceinline__ unsigned int smem_u32(const void* p) {
    return static_cast<unsigned int>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(unsigned int dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
// "memory" keeps the staged-data reads below from being hoisted above the wait.
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }

// word >> 4m  ->  half2(w[2m], w[2m+1]) with the -8 of the int4 decode folded into the sub.
__device__ __forceinline__ unsigned int deq_pair(unsigned int v) {
    unsigned int h, r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(v), "r"(0x000F000Fu), "r"(0x64006400u));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(r) : "r"(h), "r"(0x64086408u));  // half2(1032,1032)
    return r;
}

__device__ __forceinline__ void ldm_x4(unsigned int (&a)[4], unsigned int addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(addr));
}

// one mma with the two B words passed as plain scalars (no B array, no dynamic indexing)
__device__ __forceinline__ void mma_b(float (&d)[4], const unsigned int (&a)[4], unsigned int bx, unsigned int by) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(bx), "r"(by));
}

// ---- sub-batch macros.  A sub-batch covers k16 steps 2s and 2s+1 of the pair: its weight words
// are one uint4 per n-tile (C0/C1), its 8 dequant results are P0..P3 (step 2s) and P4..P7
// (step 2s+1).  P is the scalar-set prefix (p or q), D0/D1 the uint4 pair being refilled for
// sub-batch s+2, N the scalar set that sub-batch s+1 is dequantised into during s's mma.

// 8 dequant results of one uint4 pair -> named scalars P0..P7 (P0,P1 = nt0 step 2s, ...)
#define DEQ8(P, C0, C1)                                     \
    do {                                                    \
        P##0 = deq_pair((C0).x >> sh4);                     \
        P##1 = deq_pair((C0).y >> sh4);                     \
        P##2 = deq_pair((C1).x >> sh4);                     \
        P##3 = deq_pair((C1).y >> sh4);                     \
        P##4 = deq_pair((C0).z >> sh4);                     \
        P##5 = deq_pair((C0).w >> sh4);                     \
        P##6 = deq_pair((C1).z >> sh4);                     \
        P##7 = deq_pair((C1).w >> sh4);                     \
    } while (0)

// full sub-batch: refill D for s+2, dequantise s+1 into N, run the 4 mma of s against P
#define SB_FULL(G, P, N, C0, C1, D0, D1, WB, WOFF, ABO)          \
    do {                                                         \
        D0 = *reinterpret_cast<const uint4*>((WB) + (WOFF));     \
        D1 = *reinterpret_cast<const uint4*>((WB) + (WOFF) + TB);\
        DEQ8(N, C0, C1);                                         \
        ldm_x4(A1, (ABO) + 32);                                  \
        mma_b(G[0], A0, P##0, P##1);                             \
        mma_b(G[1], A0, P##2, P##3);                             \
        ldm_x4(A0, (ABO) + 64);                                  \
        mma_b(G[0], A1, P##4, P##5);                             \
        mma_b(G[1], A1, P##6, P##7);                             \
    } while (0)

// sub-batch 6: dequantise sub-batch 7 into N, no refill (7 is the pair's last chunk)
#define SB_TAIL6(G, P, N, C0, C1, ABO)                           \
    do {                                                         \
        DEQ8(N, C0, C1);                                         \
        ldm_x4(A1, (ABO) + 32);                                  \
        mma_b(G[0], A0, P##0, P##1);                             \
        mma_b(G[1], A0, P##2, P##3);                             \
        ldm_x4(A0, (ABO) + 64);                                  \
        mma_b(G[0], A1, P##4, P##5);                             \
        mma_b(G[1], A1, P##6, P##7);                             \
    } while (0)

// sub-batch 7: nothing left to dequantise and no A0 refill (step 2s+2 belongs to the next pair)
#define SB_TAIL7(G, P, ABO)                                      \
    do {                                                         \
        ldm_x4(A1, (ABO) + 32);                                  \
        mma_b(G[0], A0, P##0, P##1);                             \
        mma_b(G[1], A0, P##2, P##3);                             \
        mma_b(G[0], A1, P##4, P##5);                             \
        mma_b(G[1], A1, P##6, P##7);                             \
    } while (0)

// one 256-k pair.  WB = weight stage base of chunk A (chunk B = WB + WSB, literal offsets),
// XR = x stage offset of this pair.  Self-contained: it dequantises sub-batch 0 in its prologue,
// so no dequant state crosses the pair boundary.
#define PAIR_BODY(WB, XR)                                                     \
    do {                                                                      \
        const unsigned int abo_ = ab + (XR);                                  \
        u0 = *reinterpret_cast<const uint4*>((WB) + 0);                       \
        u1 = *reinterpret_cast<const uint4*>((WB) + TB);                      \
        v0 = *reinterpret_cast<const uint4*>((WB) + 128);                     \
        v1 = *reinterpret_cast<const uint4*>((WB) + 128 + TB);                \
        ldm_x4(A0, abo_);                                                     \
        DEQ8(p, u0, u1);                     /* sub-batch 0 -> p */           \
        float2 sA[2], sB[2];                                                  \
        sA[0] = __half22float2(__ldg(reinterpret_cast<const __half2*>(sp)));  \
        sA[1] = __half22float2(__ldg(reinterpret_cast<const __half2*>(sp + 8))); \
        sB[0] = __half22float2(__ldg(reinterpret_cast<const __half2*>(sp + n))); \
        sB[1] = __half22float2(__ldg(reinterpret_cast<const __half2*>(sp + n + 8))); \
        sp += 2 * n;                                                          \
        SB_FULL(ga, p, q, v0, v1, u0, u1, (WB), 256, abo_ + 0);               \
        SB_FULL(ga, q, p, u0, u1, v0, v1, (WB), 384, abo_ + 64);              \
        SB_FULL(ga, p, q, v0, v1, u0, u1, (WB), WSB, abo_ + 128);             \
        SB_FULL(ga, q, p, u0, u1, v0, v1, (WB), WSB + 128, abo_ + 192);       \
        fold(sA, ga);                                                         \
        SB_FULL(gb, p, q, v0, v1, u0, u1, (WB), WSB + 256, abo_ + 256);       \
        SB_FULL(gb, q, p, u0, u1, v0, v1, (WB), WSB + 384, abo_ + 320);       \
        SB_TAIL6(gb, p, q, v0, v1, abo_ + 384);                               \
        SB_TAIL7(gb, q, abo_ + 448);                                          \
        fold(sB, gb);                                                         \
    } while (0)

// ---------------------------------------------------------------- main kernel

__global__ __launch_bounds__(NTHREAD, 1) void w4a16_gemm_kernel(const __half* __restrict__ x,
                                                               const unsigned int* __restrict__ packed_w,
                                                               const __half* __restrict__ packed_s,
                                                               __half* __restrict__ y, int n, int k) {
    extern __shared__ __align__(16) unsigned char smem[];
    __half* __restrict__ xs         = reinterpret_cast<__half*>(smem);  // XBYTES of staged x
    unsigned char* __restrict__ wsm = smem + XBYTES;                    // WSMEM of staged weights

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gr   = lane >> 2;   // 0..7 : mma row / B-fragment column
    const int mi   = lane & 3;    // 0..3 : mma k-pair index

    const int rh = (warp >= 10) ? 1 : 0;              // row group (16 rows each)
    const int wg = warp - 10 * rh;                    // column group 0..9 (16 columns each)

    const int rowB    = blockIdx.y * BM;
    const int colBase = blockIdx.x * CT + WT * wg;    // this warp's first column
    const std::size_t ns = (std::size_t)n;
    const bool okW = (colBase + WT <= n);
    const int  csb = okW ? colBase : 0;               // safe column base for predicated warps

    const int ntiles = n >> 3;
    const int nch    = k >> 7;                        // 128-k chunks
    const int npair  = nch >> 1;                      // pairs of chunks (one x stage each)

    // ---- hoisted shared bases -------------------------------------------------
    const unsigned int xsb = smem_u32(xs);
    const unsigned int wsb = smem_u32(wsm);

    // x copy: threads 0..511 own two fixed 16 B items (rows xr and xr+16, k offset xj)
    const bool xcopy = (tid < 512);
    const int  xr = tid >> 5;                          // 0..15
    const int  xj = (tid & 31) * 8;                    // halves
    const unsigned int xdst0 = xsb + (unsigned int)(xr * (XS * 2) + xj * 2);
    const std::size_t k16r = (std::size_t)16 * (std::size_t)k;                  // 16 rows of x
    const __half* xsrc = x + (std::size_t)(rowB + xr) * (std::size_t)k + (std::size_t)xj + KBUF;

    // ldmatrix address: this warp's 16 rows (matrix rows are 8 consecutive x-rows, 8 halves each)
    const int lrow = 8 * ((lane >> 3) & 1) + (lane & 7);
    const int lcol = 8 * (lane >> 4);
    const unsigned int ab = smem_u32(xs + (16 * rh + lrow) * XS + lcol);

    // weights: this thread stages slot `warp` (tile 20*bx + warp); warp wg reads slots 2*wg, 2*wg+1
    const int wti = min((int)blockIdx.x * NTB + warp, ntiles - 1);   // clamp for the last block
    const std::size_t wstride = (std::size_t)ntiles * TB;            // one 128-k group
    const char* wp   = reinterpret_cast<const char*>(packed_w) + (std::size_t)wti * TB + (std::size_t)(lane * 16);
    const char* wsrc = wp + 2 * wstride;   // chunk 2gp+2 at pair gp
    const unsigned int wd0 = wsb + (unsigned int)(warp * TB + lane * 16);
    const unsigned int wd1 = wd0 + WSB;
    const unsigned int wd2 = wd0 + 2 * WSB;
    const unsigned int wd3 = wd0 + 3 * WSB;
    // this warp's shared read bases: slot 2*wg (+TB for n-tile 1), stage 0
    const unsigned char* ws0 = wsm + (2 * wg) * TB + gr * 16;

    const __half* sp = packed_s + csb + 2 * mi;   // advanced by 2n per pair
    const int sh4 = 4 * mi;                       // dequant shift of this lane

    float acc[2][4], ga[2][4], gb[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[nt][i] = 0.f; ga[nt][i] = 0.f; gb[nt][i] = 0.f; }

    // 256-k unit of x (pair `p` = chunks 2p, 2p+1) into the stage at offset `dst`
    auto issue_x = [&](const __half* src, unsigned int dst) {
        if (xcopy) {
            cp_async16(dst, src);
            cp_async16(dst + 16 * XS * 2, src + k16r);
        }
    };
    // this thread's weight slot of one chunk into the stage at `d` (one cp.async per thread)
    auto issue_w = [&](const char* s, unsigned int d) { cp_async16(d, s); };
    // fold one 128-k group with its fp32 scales and reset its accumulator
    auto fold = [&](const float2 (&sc)[2], float (&G)[2][4]) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            acc[nt][0] = fmaf(sc[nt].x, G[nt][0], acc[nt][0]);
            acc[nt][1] = fmaf(sc[nt].y, G[nt][1], acc[nt][1]);
            acc[nt][2] = fmaf(sc[nt].x, G[nt][2], acc[nt][2]);
            acc[nt][3] = fmaf(sc[nt].y, G[nt][3], acc[nt][3]);
            G[nt][0] = 0.f; G[nt][1] = 0.f; G[nt][2] = 0.f; G[nt][3] = 0.f;
        }
    };

    // named weight buffers and A fragments: u0/u1 = n-tiles 0/1 of one uint4 pair, v0/v1 the other.
    // p0..p7 hold the 8 dequantised words of sub-batch s, q0..q7 those of sub-batch s+1 (they are
    // produced during the mma phase of s), so no dequant output is ever dynamically indexed.
    uint4 u0, u1, v0, v1;
    unsigned int A0[4], A1[4];
    unsigned int p0, p1, p2, p3, p4, p5, p6, p7;
    unsigned int q0, q1, q2, q3, q4, q5, q6, q7;

    // ---- prologue: x pair 0, weight chunks 0 and 1 (stages 0, 1), one commit group ----
    if (nch > 0) { issue_w(wp, wd0); issue_x(xsrc - KBUF, xdst0); }
    if (nch > 1) issue_w(wp + wstride, wd1);
    cp_commit();

    // x stage offsets by name: read now (xA), written for the next pair (xB), spare (xC)
    unsigned int xA = 0, xB = XSB, xC = 2 * XSB;

    // Two pairs per iteration: an even pair reads weight stages 0/1 and refills 2/3, an odd pair
    // reads 2/3 and refills 0/1, so no stage index is computed at run time.
    int np = npair;
#pragma unroll 1
    for (; np > 0; np -= 2) {
        // ---- even pair: weight stages 0/1, x stage xA; refill stages 2/3 and x stage xB ----
        cp_wait<0>();          // x for this pair + weight chunks 2gp, 2gp+1 complete
        __syncthreads();       // the stages refilled below were last read before this barrier
        if (np >= 2) {
            issue_x(xsrc, xdst0 + xB);
            issue_w(wsrc, wd2);              // chunk 2gp+2 -> stage 2
            issue_w(wsrc + wstride, wd3);    // chunk 2gp+3 -> stage 3
        }
        cp_commit();
        PAIR_BODY(ws0, xA);
        wsrc += 2 * wstride;
        xsrc += KBUF;

        if (np >= 2) {
            // ---- odd pair: weight stages 2/3, x stage xB; refill stages 0/1 and x stage xC ----
            cp_wait<0>();
            __syncthreads();
            issue_x(xsrc, xdst0 + xC);
            issue_w(wsrc, wd0);              // chunk 2gp+4 -> stage 0
            issue_w(wsrc + wstride, wd1);    // chunk 2gp+5 -> stage 1
            cp_commit();
            PAIR_BODY(ws0 + 2 * WSB, xB);
            wsrc += 2 * wstride;
            xsrc += KBUF;
            // pair 2i reads xA and fills xB, pair 2i+1 reads xB and fills xC, so the next pair
            // 2i+2 reads xC and the freed stage is xA: rotate the three offsets by name.
            const unsigned int t = xA; xA = xC; xC = xB; xB = t;
        }
    }

    // ---- epilogue: c0/c1 -> row gr, c2/c3 -> row gr+8, columns colBase + 8*nt + 2m
    if (okW) {
        const std::size_t r_lo = (std::size_t)(rowB + 16 * rh + gr) * ns;
        const std::size_t r_hi = r_lo + 8 * ns;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const std::size_t cc = (std::size_t)(colBase + 8 * nt + 2 * mi);
            *reinterpret_cast<__half2*>(y + r_lo + cc) = __floats2half2_rn(acc[nt][0], acc[nt][1]);
            *reinterpret_cast<__half2*>(y + r_hi + cc) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
        }
    }
}

}  // namespace w4g


inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int ntiles = n / 8;
    const int nch    = k / W4_GROUP;
    const int nw     = k / 8;
    const dim3 gw(ntiles, nch);
    w4g::repack_w_kernel<<<gw, 32, 0, stream>>>(qweight, packed_w, nw, ntiles);
    const dim3 gs((nch + 63) / 64, n);
    w4g::repack_s_kernel<<<gs, 64, 0, stream>>>(scales, packed_s, n, nch);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    // 3 x stages (50.7 KB) + 4 block-shared weight stages (40 KB) = 91.6 KB of dynamic shared:
    // opt in once, one block (20 warps) per SM.
    static bool attr_done = false;
    if (!attr_done) {
        cudaFuncSetAttribute(reinterpret_cast<const void*>(w4g::w4a16_gemm_kernel),
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)w4g::DYN);
        attr_done = true;
    }
    const dim3 grid((n + w4g::CT - 1) / w4g::CT, 64 / w4g::BM);
    w4g::w4a16_gemm_kernel<<<grid, w4g::NTHREAD, w4g::DYN, stream>>>(x, packed_w, packed_s, y, n, k);
    (void)m;
}
