// W4A16 GEMM for m=64, n=11008, k=4096 (FP16 x, int4 weights, one FP16 scale per 128 k).
// Only this file is editable.
//
// Round 12 (from round 11): identical arithmetic, only loads / loop structure touched.
//  1. A fragments are double buffered *per k16 step* (slot = step & 1): inside a 256-k pair the
//     16 ldmatrix.x4 are issued exactly once each (round 11 issued the m-tile-1 pair twice),
//     while the mma still see the same (mt,nt) rotation and the same b[] index pattern.
//  2. The pair body is a macro; the hot loop runs two pairs (4 chunks) per iteration so every
//     weight stage index and copy source is a compile-time literal (no `par ? wd1 : wd3`).
//  3. All copies in the hot loop are unconditional; the last two pairs run in a peeled tail
//     with the two range predicates (npair = 16 at the tested shape).
//  4. The copy path uses one x pointer advanced by 256 halves per pair plus constant offsets,
//     so no per-iteration 64-bit address math is left in the loop.
// k order, the ga/gb split, deq_pair, the fmaf(sx, ga+gb, acc) fold, the layouts, the tiling,
// the stage schedule and the epilogue are bit-identical to round 11.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k

namespace w4g {

constexpr int BM      = 32;                 // rows per block
constexpr int CT      = 160;                // columns per block (10 warps x 16)
constexpr int NTHREAD = 320;                // 10 warps
constexpr int XS      = 264;                // padded shared row stride (halves), 256 k per stage
constexpr int XSTG    = 3;                  // x stages (256 k each)
constexpr int XSB     = BM * XS * 2;        // 16896 bytes per x stage
constexpr int XBYTES  = XSTG * XSB;         // 50688 bytes of staged x
constexpr int KBUF    = 256;                // k halves per x stage
constexpr int TC      = 8;                  // columns per weight tile
constexpr int TB      = 512;                // bytes of one chunk of one weight tile
constexpr int NTB     = CT / TC;            // 20 weight tiles per block
constexpr int WSB     = NTB * TB;           // 10240 bytes per weight stage
constexpr int WSTG    = 4;                  // weight stages (warp-private)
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

__device__ __forceinline__ void mma16816(float (&d)[4], const unsigned int (&a)[4], const unsigned int (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// ---------------------------------------------------------------- main kernel

__global__ __launch_bounds__(NTHREAD) void w4a16_gemm_kernel(const __half* __restrict__ x,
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

    const int rowB    = blockIdx.y * BM;
    const int colBase = blockIdx.x * CT + 16 * warp;
    const std::size_t ns = (std::size_t)n;
    const bool okW = (colBase + 16 <= n);
    const int  csb = okW ? colBase : 0;              // safe column base for predicated warps

    const int ntiles = n >> 3;
    const int nch    = k >> 7;                       // 128-k chunks
    const int npair  = nch >> 1;                     // pairs of chunks (one x stage each)

    // ---- hoisted shared bases -------------------------------------------------
    const unsigned int xsb = smem_u32(xs);
    const unsigned int wsb = smem_u32(wsm);

    // x copy: threads 0..255 own four fixed 16 B items (rows warp, warp+8, warp+16, warp+24)
    const unsigned int xdst0 = xsb + (unsigned int)(warp * (XS * 2) + lane * 16);
    const bool xcopy = (tid < 256);
    const std::size_t k8 = (std::size_t)8 * (std::size_t)k;                       // 8 rows of x
    const __half* xsrc = x + (std::size_t)(rowB + warp) * (std::size_t)k + (std::size_t)(lane * 8) + KBUF;

    // ldmatrix address (matrix rows are 8 consecutive x-rows, 8 halves each)
    const int lrow = 8 * ((lane >> 3) & 1) + (lane & 7);
    const int lcol = 8 * (lane >> 4);
    const unsigned int ab = smem_u32(xs + lrow * XS + lcol);

    // weights: this warp owns tiles 20*bx + 2w and +2w+1, 2 x 16 B per lane
    const int wslot = 2 * warp + (lane >> 4);
    const int woff  = (lane & 15) * 16;
    const int wti   = min((int)blockIdx.x * NTB + wslot, ntiles - 1);   // clamp for the last block
    const std::size_t wstride = (std::size_t)ntiles * TB;               // one 128-k group
    const char* wp   = reinterpret_cast<const char*>(packed_w) + (std::size_t)wti * TB + woff;
    const char* wsrc = wp + 3 * wstride;   // next chunk to prefetch (+2 chunks per pair)
    const unsigned int wlane = (unsigned int)(wslot * TB + woff);
    const unsigned int wd0 = wsb + wlane;
    const unsigned int wd1 = wd0 + WSB;
    const unsigned int wd2 = wd0 + 2 * WSB;
    const unsigned int wd3 = wd0 + 3 * WSB;
    // shared read base for this warp's two weight tiles; stage s sits at wpA0 + s * WSB
    const unsigned char* wpA0 = wsm + (2 * warp) * TB + gr * 16;

    const __half* sp = packed_s + csb + 2 * mi;   // advanced by 2n per pair

    float acc[2][2][4], ga[2][2][4], gb[2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) { acc[mt][nt][i] = 0.f; ga[mt][nt][i] = 0.f; gb[mt][nt][i] = 0.f; }

    // 256-k unit of x (pair `p` = chunks 2p, 2p+1) into the stage at offset `dst`
    auto issue_x = [&](const __half* src, unsigned int dst) {
        if (xcopy) {
            cp_async16(dst, src);
            cp_async16(dst + 8 * XS * 2, src + k8);
            cp_async16(dst + 16 * XS * 2, src + 2 * k8);
            cp_async16(dst + 24 * XS * 2, src + 3 * k8);
        }
    };
    // this warp's two weight tiles of one chunk into the stage at `d`
    auto issue_w = [&](const char* s, unsigned int d) {
        cp_async16(d, s);
        cp_async16(d + 256, s + 256);
    };
    // one batch = 4 k16 steps of one chunk.  Split into "issue the 4 LDS.128" and "dequantise",
    // so the shared load of batch i+1 can be issued a whole batch before its deq_pair consumes it.
    auto load_w = [&](const unsigned char* ws, uint4 (&q)[4]) {
        q[0] = *reinterpret_cast<const uint4*>(ws);          // k16 4t,   4t+1   (n-tile 0)
        q[1] = *reinterpret_cast<const uint4*>(ws + 128);    // k16 4t+2, 4t+3   (n-tile 0)
        q[2] = *reinterpret_cast<const uint4*>(ws + TB);     // n-tile 1
        q[3] = *reinterpret_cast<const uint4*>(ws + TB + 128);
    };
    auto deq_w = [&](const uint4 (&q)[4], unsigned int (&b)[2][4][2]) {
        const int sh = 4 * mi;
        b[0][0][0] = deq_pair(q[0].x >> sh); b[0][0][1] = deq_pair(q[0].y >> sh);
        b[0][1][0] = deq_pair(q[0].z >> sh); b[0][1][1] = deq_pair(q[0].w >> sh);
        b[0][2][0] = deq_pair(q[1].x >> sh); b[0][2][1] = deq_pair(q[1].y >> sh);
        b[0][3][0] = deq_pair(q[1].z >> sh); b[0][3][1] = deq_pair(q[1].w >> sh);
        b[1][0][0] = deq_pair(q[2].x >> sh); b[1][0][1] = deq_pair(q[2].y >> sh);
        b[1][1][0] = deq_pair(q[2].z >> sh); b[1][1][1] = deq_pair(q[2].w >> sh);
        b[1][2][0] = deq_pair(q[3].x >> sh); b[1][2][1] = deq_pair(q[3].y >> sh);
        b[1][3][0] = deq_pair(q[3].z >> sh); b[1][3][1] = deq_pair(q[3].w >> sh);
    };
    // One k16 step's A fragments: 2 ldmatrix.x4 (m-tile 0 and 1).  A is double buffered *per
    // k-step* (slot = step & 1) so every LDSM is issued exactly once: step s+1's LDSM goes into
    // the slot that step s-1 just finished using.
    auto ldsmN = [&](unsigned int abo, unsigned int (&a)[2][4]) {
        ldm_x4(a[0], abo);
        ldm_x4(a[1], abo + 16 * XS * 2);
    };
    // the 4 mma of one k16 step, (mt,nt) = (0,0),(0,1),(1,0),(1,1) as before
    auto mma_step = [&](const unsigned int (&a)[2][4], const unsigned int (&b)[2][4][2], int ks,
                        float (&G)[2][2][4]) {
        mma16816(G[0][0], a[0], b[0][ks]);
        mma16816(G[0][1], a[0], b[1][ks]);
        mma16816(G[1][0], a[1], b[0][ks]);
        mma16816(G[1][1], a[1], b[1][ks]);
    };
    // fold the two halves of a 128-k group with its fp32 scale and reset them
    auto fold = [&](const float (&sx)[2], const float (&sy)[2]) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                acc[mt][nt][0] = fmaf(sx[nt], ga[mt][nt][0] + gb[mt][nt][0], acc[mt][nt][0]);
                acc[mt][nt][1] = fmaf(sy[nt], ga[mt][nt][1] + gb[mt][nt][1], acc[mt][nt][1]);
                acc[mt][nt][2] = fmaf(sx[nt], ga[mt][nt][2] + gb[mt][nt][2], acc[mt][nt][2]);
                acc[mt][nt][3] = fmaf(sy[nt], ga[mt][nt][3] + gb[mt][nt][3], acc[mt][nt][3]);
#pragma unroll
                for (int i = 0; i < 4; ++i) { ga[mt][nt][i] = 0.f; gb[mt][nt][i] = 0.f; }
            }
    };

    // ---- prologue: weight chunks 0..2 and x pair 0, one commit group each -------------
    if (nch > 0) { issue_w(wp, wd0); issue_x(xsrc - KBUF, xdst0); }
    cp_commit();
    if (nch > 1) issue_w(wp + wstride, wd1);
    cp_commit();
    if (nch > 2) issue_w(wp + 2 * wstride, wd0 + 2 * WSB);
    cp_commit();

    // ---- one pair = 2 chunks (256 k) = 4 batches of 4 k-steps: (A,0) (A,1) (B,0) (B,1) -----
    // The pair body is a macro so that the 4-chunk unrolled hot loop can repeat it with
    // compile-time weight-stage / x-stage offsets and unconditional copies.  Inside a pair the
    // batches are software pipelined exactly as in round 11 (weight LDS.128 one batch ahead, all
    // independent instructions hoisted); the A fragments are now double buffered per k-step, so
    // each (m-tile, k-step) ldmatrix.x4 is issued exactly once per pair instead of twice.
    uint4 qb0[4], qb1[4];
    unsigned int bdec[2][4][2];
    unsigned int a0[2][4], a1[2][4];

#define W4_PAIR(WBASE, XOFF, XW, XSRC, WDTOP, WDMID, WSTOP, WSMID, GTOP, GMID)                 \
    {                                                                                           \
        if (GTOP) { issue_x((XSRC), xdst0 + (XW)); issue_w((WSTOP), (WDTOP)); }                  \
        cp_commit();                                                                            \
        const unsigned char* wsA = wpA0 + (WBASE);                                              \
        const unsigned int  aboA = ab + (XOFF);                                                 \
        const float2 fA0 = __half22float2(__ldg(reinterpret_cast<const __half2*>(sp)));          \
        const float2 fA1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(sp + 8)));      \
        const float2 fB0 = __half22float2(__ldg(reinterpret_cast<const __half2*>(sp + n)));      \
        const float2 fB1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(sp + n + 8)));  \
        const float sxA[2] = {fA0.x, fA1.x}, syA[2] = {fA0.y, fA1.y};                           \
        const float sxB[2] = {fB0.x, fB1.x}, syB[2] = {fB0.y, fB1.y};                           \
        sp += 2 * n;                                                                            \
        ldsmN(aboA,        a0);                 /* step 0 */                                 \
        load_w(wsA, qb0);                       /* batch 0 raw */                               \
        ldsmN(aboA + 32u,  a1);                 /* step 1 */                                    \
        load_w(wsA + 256, qb1);                 /* batch 1 raw (k16 4..7) */                               \
        deq_w(qb0, bdec);                       /* batch 0 decoded */                           \
        load_w(wsA + WSB, qb0);                 /* batch 2 raw (chunk B, k16 0..3) */                               \
        /* ---- chunk A, k-steps 0..3 -> ga.  A slot (step & 1) is refilled with step s+2 right   \
           after step s's mma read it, so each LDSM is issued once and still has ~6 instructions  \
           of cover.  Weights: deq(b1) -> 8 mma, deq(b2)/deq(b3) -> 16 mma of cover. */           \
        mma_step(a0, bdec, 0, ga);  ldsmN(aboA + 64u,  a0);  /* step 2 */                        \
        mma_step(a1, bdec, 1, ga);  ldsmN(aboA + 96u,  a1);  /* step 3 */                        \
        mma_step(a0, bdec, 2, ga);  ldsmN(aboA + 128u, a0);  /* step 4 */                        \
        mma_step(a1, bdec, 3, ga);  ldsmN(aboA + 160u, a1);  /* step 5 */                        \
        deq_w(qb1, bdec);                       /* batch 1 decoded */                           \
        load_w(wsA + WSB + 256, qb1);           /* batch 3 raw (chunk B, k16 4..7) */                               \
        /* ---- chunk A, k-steps 4..7 -> ga, then fold A */                                       \
        mma_step(a0, bdec, 0, ga);  ldsmN(aboA + 192u, a0);  /* step 6 */                        \
        mma_step(a1, bdec, 1, ga);  ldsmN(aboA + 224u, a1);  /* step 7 */                        \
        mma_step(a0, bdec, 2, ga);  ldsmN(aboA + 256u, a0);  /* step 8 */                        \
        mma_step(a1, bdec, 3, ga);  ldsmN(aboA + 288u, a1);  /* step 9 */                        \
        fold(sxA, syA);                                                                          \
        deq_w(qb0, bdec);                       /* batch 2 decoded */                            \
        /* mid-pair prefetch (chunk 2p+4 -> stage (2p)&3) runs over the stage chunk A just read, */ \
        /* so every lane must be done with it: __syncwarp() first (round 9 fix)                 */ \
        __syncwarp();                                                                            \
        if (GMID) issue_w((WSMID), (WDMID));                                                     \
        cp_commit();                                                                             \
        /* ---- chunk B, k-steps 8..11 -> gb */                                                   \
        mma_step(a0, bdec, 0, gb);  ldsmN(aboA + 320u, a0);  /* step 10 */                       \
        mma_step(a1, bdec, 1, gb);  ldsmN(aboA + 352u, a1);  /* step 11 */                       \
        mma_step(a0, bdec, 2, gb);  ldsmN(aboA + 384u, a0);  /* step 12 */                       \
        mma_step(a1, bdec, 3, gb);  ldsmN(aboA + 416u, a1);  /* step 13 */                       \
        deq_w(qb1, bdec);                       /* batch 3 decoded */                            \
        /* ---- chunk B, k-steps 12..15 -> gb, then fold B */                                     \
        mma_step(a0, bdec, 0, gb);  ldsmN(aboA + 448u, a0);  /* step 14 */                       \
        mma_step(a1, bdec, 1, gb);  ldsmN(aboA + 480u, a1);  /* step 15 */                       \
        mma_step(a0, bdec, 2, gb);                                                               \
        mma_step(a1, bdec, 3, gb);                                                               \
        fold(sxB, syB);                                                                         \
    }

    // ---- hot loop: two pairs (4 chunks) per iteration.  Chunk c lives in weight stage c & 3, so
    // inside a 4-chunk group every stage index and every copy source is a compile-time literal and
    // no copy needs a predicate.  x stage of pair p is p % 3 (rotated by two per iteration).
    unsigned int xrd = 0;                              // x stage read by the current pair
    const int nmain = (npair >= 3) ? ((npair - 2) & ~1) : 0;   // pairs handled without predicates

#pragma unroll 1
    for (int gq = 0; gq < (nmain >> 1); ++gq) {
        unsigned int xrd1 = xrd + XSB; if (xrd1 >= XBYTES) xrd1 -= XBYTES;
        unsigned int xrd2 = xrd1 + XSB; if (xrd2 >= XBYTES) xrd2 -= XBYTES;

        cp_wait<1>();          // group 2p-2 complete: x for this pair, weights up to chunk 2p+1
        __syncthreads();       // the x stage refilled below was last read at pair p-2
        W4_PAIR(0, xrd, xrd1, xsrc, wd3, wd0, wsrc, wsrc + wstride, 1, 1);

        cp_wait<1>();
        __syncthreads();
        W4_PAIR(2 * WSB, xrd1, xrd2, xsrc + KBUF, wd1, wd2, wsrc + 2 * wstride,
                wsrc + 3 * wstride, 1, 1);

        xsrc += 2 * KBUF;
        wsrc += 4 * wstride;
        xrd   = xrd2;
    }

    // ---- peeled tail: the last pairs, whose prefetches would run past npair.  Same body, runtime
    // stage offsets and guarded copies; two iterations at the tested shape (npair = 16).
#pragma unroll 1
    for (int p = nmain; p < npair; ++p) {
        cp_wait<1>();
        __syncthreads();
        const unsigned int xw = (xrd + XSB >= XBYTES) ? (xrd + XSB - XBYTES) : (xrd + XSB);
        const unsigned int wtop = (unsigned int)(((2 * p + 3) & 3) * WSB);
        const unsigned int wmid = (unsigned int)(((2 * p + 4) & 3) * WSB);
        W4_PAIR(((2 * p) & 3) * WSB, xrd, xw, xsrc, wtop, wmid, wsrc, wsrc + wstride,
                (p + 1 < npair), (p + 2 < npair));
        wsrc += 2 * wstride;
        xsrc += KBUF;
        xrd   = xw;
    }

    // ---- epilogue: c0/c1 -> row gr, c2/c3 -> row gr+8, columns 2m, 2m+1
    if (okW) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const std::size_t r_lo = (std::size_t)(rowB + 16 * mt + gr) * ns;
            const std::size_t r_hi = r_lo + 8 * ns;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const std::size_t cc = (std::size_t)(colBase + 8 * nt + 2 * mi);
                *reinterpret_cast<__half2*>(y + r_lo + cc) = __floats2half2_rn(acc[mt][nt][0], acc[mt][nt][1]);
                *reinterpret_cast<__half2*>(y + r_hi + cc) = __floats2half2_rn(acc[mt][nt][2], acc[mt][nt][3]);
            }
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
    // 3 x stages (50.7 KB) + 4 warp-private weight stages (40 KB) = 91.6 KB of dynamic shared:
    // opt in once, one block per SM.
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
