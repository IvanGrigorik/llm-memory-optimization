// W4A16 GEMM for m=64, n=11008, k=4096 (FP16 x, int4 weights, one FP16 scale per 128 k).
// Only this file is editable.
//
// Round 25 (from round 23): pure index refactor, no scheduling / staging / arithmetic change.
//  * every rotating stage offset (weight read/write, scale read/write, x read/write) is now a
//    register advanced by a constant per pair instead of a `par ? a : b` select, and the write
//    stages are derived from the read stage with one xor (they are the two stages not read);
//  * `par` is gone, `gp + 1 < npair` became the hoisted `gp < glast`, the x read offset is taken
//    from the previous write offset (xR = xW) so only one mod-3 wrap remains;
//  * all per-thread bases (write slot, read slot, scale offset) are hoisted 32-bit offsets.
//  * the dead host-side L2 access-policy-window block was deleted (it never changed DRAM bytes).
// Round 23 (from round 22): scales staged in shared memory with cp.async (2 stages x 2 groups x
// 320 B, stage = pair parity, 40 threads stage pair gp+1 with the weight copies so cp_wait<0>
// covers them; every warp reads its 8 half2 with LDS, 4-lane broadcast, no bank conflict).
//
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
constexpr int SSB     = 320;                // bytes of packed_s per 128-k group (160 cols x 2 B)
constexpr int SSMEM   = 4 * SSB;            // 2 stages x 2 groups = 1280 bytes of staged scales
constexpr int DYN     = XBYTES + WSMEM + SSMEM;   // 92928 bytes of dynamic shared memory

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

// ---- sub-batch macros -------------------------------------------------------------------
// A sub-batch covers k16 steps 2s and 2s+1 of the pair.  P0..P3 are the dequantised weight
// words of step 2s (n-tile 0: P0,P1 / n-tile 1: P2,P3), P4..P7 those of step 2s+1.
// Round 16: the 8 deq_pair of sub-batch s+1 (into the N set) are issued *between* the mma of
// sub-batch s instead of in a burst in front of them, so the ALU and tensor pipes are fed in the
// same instruction window.  P and N are two static named scalar sets (p / q), so nothing is
// dynamically indexed and ptxas emits no register shuffle.

// 8 dequantised words of one uint4 pair -> named scalars P0..P7
#define W4_DEQ8(P, C0, C1)                                                          \
    do {                                                                         \
        P##0 = deq_pair((C0).x >> sh4);                                          \
        P##1 = deq_pair((C0).y >> sh4);                                          \
        P##2 = deq_pair((C1).x >> sh4);                                          \
        P##3 = deq_pair((C1).y >> sh4);                                          \
        P##4 = deq_pair((C0).z >> sh4);                                          \
        P##5 = deq_pair((C0).w >> sh4);                                          \
        P##6 = deq_pair((C1).z >> sh4);                                          \
        P##7 = deq_pair((C1).w >> sh4);                                          \
    } while (0)

// one sub-batch: refill D with the words of sub-batch s+2, dequantise sub-batch s+1 (C) into N,
// then run the 4 mma of sub-batch s (P).  A1 holds the A fragment of step 2s+1, A0 that of 2s.
#define W4_SB(G, P, N, C0, C1, D0, D1, WOFF, ABO)                                   \
    do {                                                                         \
        D0 = *reinterpret_cast<const uint4*>(wsA + (WOFF));                       \
        D1 = *reinterpret_cast<const uint4*>(wsA + (WOFF) + TB);                  \
        W4_DEQ8(N, C0, C1);                                                         \
        unsigned int A1[4];                                                      \
        ldm_x4(A1, (ABO) + 32);                                                  \
        mma_b(G[0], A0, P##0, P##1);                                             \
        mma_b(G[1], A0, P##2, P##3);                                             \
        ldm_x4(A0, (ABO) + 64);                                                  \
        mma_b(G[0], A1, P##4, P##5);                                             \
        mma_b(G[1], A1, P##6, P##7);                                             \
    } while (0)

// sub-batch 6: dequantise sub-batch 7 into N, no refill (7 is the pair's last chunk)
#define W4_SB6(G, P, N, C0, C1, ABO)                                                \
    do {                                                                         \
        W4_DEQ8(N, C0, C1);                                                         \
        unsigned int A1[4];                                                      \
        ldm_x4(A1, (ABO) + 32);                                                  \
        mma_b(G[0], A0, P##0, P##1);                                             \
        mma_b(G[1], A0, P##2, P##3);                                             \
        ldm_x4(A0, (ABO) + 64);                                                  \
        mma_b(G[0], A1, P##4, P##5);                                             \
        mma_b(G[1], A1, P##6, P##7);                                             \
    } while (0)

// sub-batch 7: nothing left to dequantise and no A0 refill (step 2s+2 belongs to the next pair)
#define W4_SB7(G, P, ABO)                                                           \
    do {                                                                         \
        unsigned int A1[4];                                                      \
        ldm_x4(A1, (ABO) + 32);                                                  \
        mma_b(G[0], A0, P##0, P##1);                                             \
        mma_b(G[1], A0, P##2, P##3);                                             \
        mma_b(G[0], A1, P##4, P##5);                                             \
        mma_b(G[1], A1, P##6, P##7);                                             \
    } while (0)

// ---------------------------------------------------------------- main kernel

__global__ __launch_bounds__(NTHREAD, 1) void w4a16_gemm_kernel(const __half* __restrict__ x,
                                                               const unsigned int* __restrict__ packed_w,
                                                               const __half* __restrict__ packed_s,
                                                               __half* __restrict__ y, int n, int k) {
    extern __shared__ __align__(16) unsigned char smem[];
    __half* __restrict__ xs         = reinterpret_cast<__half*>(smem);  // XBYTES of staged x
    unsigned char* __restrict__ wsm = smem + XBYTES;                    // WSMEM of staged weights
    unsigned char* __restrict__ ssm = smem + XBYTES + WSMEM;            // SSMEM of staged scales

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

    const int ntiles = n >> 3;
    const int nch    = k >> 7;                        // 128-k chunks
    const int npair  = nch >> 1;                      // pairs of chunks (one x stage each)

    // ---- hoisted shared bases -------------------------------------------------
    const unsigned int xsb = smem_u32(xs);
    const unsigned int wsb = smem_u32(wsm);
    const unsigned int ssb = smem_u32(ssm);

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
    const unsigned int wdBase = wsb + (unsigned int)(warp * TB + lane * 16);   // stage-0 write slot
    // this warp's read slot, stage 0 (slot 2*wg; +TB gives n-tile 1, +WSB gives chunk B)
    const unsigned int wsBase = (unsigned int)((2 * wg) * TB + gr * 16);

    const int sh4 = 4 * mi;                       // dequant shift of this lane (hoisted)
    // staged scales: stage = pair parity, group 0/1 = chunk A/B, then 160 columns of packed_s
    const unsigned int sOff = (unsigned int)((WT * wg + 2 * mi) * 2);   // byte offset of this lane's half2 in a group
    const bool scopy = (tid < 40);                // 40 threads stage 2 x 320 B (8 halves each)
    const int  sgrp  = tid / 20;                  // 0/1: 128-k group (= chunk A/B)
    const int  ssoff = (tid % 20) * 16;           // byte offset inside the 320-byte group
    const unsigned int sdst0 = ssb + (unsigned int)(sgrp * SSB + ssoff);   // stage 0
    // Source column clamped to the last in-range 8-column slot: only the 32 columns past n of the
    // last block are affected (their warps are predicated off), so no read past packed_s.
    const int scol = min((int)blockIdx.x * CT + ssoff / 2, n - 8);
    // one source pointer for the scales: it always points at the pair staged next (pair 1 when
    // gp = 0), so the prologue reads back by 2*ns and the loop advances it by 2*ns.
    const __half* ssrc = packed_s + (std::size_t)sgrp * ns + scol + 2 * ns;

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

    // ---- prologue: x pair 0, weight chunks 0 and 1 (stages 0, 1), one commit group ----
    if (nch > 0) { issue_w(wp, wdBase); issue_x(xsrc - KBUF, xdst0); }
    if (nch > 1) issue_w(wp + wstride, wdBase + WSB);
    if (nch > 0 && scopy) cp_async16(sdst0, ssrc - 2 * ns);   // scales of pair 0 -> stage 0
    cp_commit();

    // rotating stage offsets: each is advanced by a constant at the end of the pair, so the loop
    // body contains no select and no multiplication for them.
    unsigned int wSO = 0;                 // weight stage read by this pair: (2gp)&3 -> 0 / 2*WSB
    unsigned int sSO = 0;                 // scale stage read by this pair:  gp&1   -> 0 / 2*SSB
                                          // (the stage written for gp+1 is sSO ^ 2*SSB)
    unsigned int xR = 0;                  // x stage read by this pair:  (gp % 3) * XSB
    unsigned int xW = XSB;                // x stage written for gp+1:  ((gp+1) % 3) * XSB
    const int glast = npair - 1;          // hoisted `gp + 1 < npair`

    // A pair = chunk A (x half offset 0, weight stage (2gp)&3) + chunk B (offset 256 B, stage
    // (2gp+1)&3), split into 8 sub-batches of 2 k16 steps.  Chunk A fills ga (fold with sA after
    // sub-batch 3), chunk B fills gb (fold with sB after sub-batch 7) -- two straight-line
    // halves, no run-time accumulator selection.
#pragma unroll 1
    for (int gp = 0; gp < npair; ++gp) {
        cp_wait<0>();          // x for this pair + weight chunks 2gp, 2gp+1 complete
        __syncthreads();       // the stages refilled below were last read before this barrier
        if (gp < glast) {
            issue_x(xsrc, xdst0 + xW);
            // the two stages written for the next pair are exactly the two this pair does not
            // read, i.e. the read offset with bit 2*WSB flipped (both are single-bit values).
            const unsigned int wW = wSO ^ (2 * WSB);
            issue_w(wsrc, wdBase + wW);                  // chunk 2gp+2 -> stage (2gp+2)&3
            issue_w(wsrc + wstride, wdBase + wW + WSB);  // chunk 2gp+3 -> stage (2gp+3)&3
            if (scopy) cp_async16(sdst0 + (sSO ^ (2 * SSB)), ssrc);   // scales of pair gp+1
        }
        cp_commit();

        const unsigned char* wsA = wsm + (wsBase + wSO);   // stage (2gp)&3
        const unsigned int aboA = ab + xR;                 // chunk A: x half offset 0

        float2 sA[2], sB[2];       // per n-tile fp32 scales of the two chunks (from shared)
        const unsigned char* ssp = ssm + (sOff + sSO);   // stage (2gp)&1, this lane's half2
        sA[0] = __half22float2(*reinterpret_cast<const __half2*>(ssp));
        sA[1] = __half22float2(*reinterpret_cast<const __half2*>(ssp + 16));
        sB[0] = __half22float2(*reinterpret_cast<const __half2*>(ssp + SSB));
        sB[1] = __half22float2(*reinterpret_cast<const __half2*>(ssp + SSB + 16));

        // Explicit register dataflow: u0/u1 = weight words of n-tiles 0/1 for sub-batch s,
        // v0/v1 = the same for sub-batch s+1, p0..p7 = dequantised words of s, q0..q7 = those of
        // s+1 (produced inside the mma phase of s), A0 = A fragment of the current k16 step.
        uint4 u0, u1, v0, v1;
        unsigned int A0[4];
        unsigned int p0, p1, p2, p3, p4, p5, p6, p7;
        unsigned int q0, q1, q2, q3, q4, q5, q6, q7;
        u0 = *reinterpret_cast<const uint4*>(wsA);                 // sub-batch 0 words
        u1 = *reinterpret_cast<const uint4*>(wsA + TB);
        v0 = *reinterpret_cast<const uint4*>(wsA + 128);           // sub-batch 1 words
        v1 = *reinterpret_cast<const uint4*>(wsA + 128 + TB);
        ldm_x4(A0, aboA);                                          // A of step 0
        W4_DEQ8(p, u0, u1);                                           // sub-batch 0 -> p

        // ---- chunk A: sub-batches 0..3 -> ga -------------------------------------
        W4_SB(ga, p, q, v0, v1, u0, u1, 256, aboA + 0);           // refill 2, deq 1, mma 0
        W4_SB(ga, q, p, u0, u1, v0, v1, 384, aboA + 64);          // refill 3, deq 2, mma 1
        W4_SB(ga, p, q, v0, v1, u0, u1, WSB, aboA + 128);         // refill 4, deq 3, mma 2
        W4_SB(ga, q, p, u0, u1, v0, v1, WSB + 128, aboA + 192);   // refill 5, deq 4, mma 3
        fold(sA, ga);

        // ---- chunk B: sub-batches 4..7 -> gb -------------------------------------
        W4_SB(gb, p, q, v0, v1, u0, u1, WSB + 256, aboA + 256);   // refill 6, deq 5, mma 4
        W4_SB(gb, q, p, u0, u1, v0, v1, WSB + 384, aboA + 320);   // refill 7, deq 6, mma 5
        W4_SB6(gb, p, q, v0, v1, aboA + 384);                     // deq 7, mma 6
        W4_SB7(gb, q, aboA + 448);                                // mma 7
        fold(sB, gb);

        // ---- rotate the stage offsets and the global pointers
        wsrc += 2 * wstride;
        ssrc += 2 * ns;
        xsrc += KBUF;
        wSO ^= 2 * WSB;      // (2gp)&3 -> (2gp+2)&3 : the two offsets are the two single-bit values
        sSO ^= 2 * SSB;      // gp&1 -> (gp+1)&1
        xR = xW;             // next pair reads the stage written for it
        xW += XSB; if (xW >= XBYTES) xW -= XBYTES;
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
    // 3 x stages (50.7 KB) + 4 block-shared weight stages (40 KB) + 2 x 2 staged scale groups
    // (1.25 KB) = 92,928 B of dynamic shared: opt in once, one block (20 warps) per SM.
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
