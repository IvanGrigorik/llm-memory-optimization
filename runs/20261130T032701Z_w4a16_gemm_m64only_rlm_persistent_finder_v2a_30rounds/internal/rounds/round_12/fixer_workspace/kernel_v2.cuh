// W4A16 GEMM for m=64, n=11008, k=4096 (FP16 x, int4 weights, one FP16 scale per 128 k).
// Only this file is editable.
//
// Round 11 (from round 9/10): identical arithmetic, only *independent* instructions reordered.
// The kernel was latency-bound, not pipe-bound: `long_scoreboard` 2.06 was the LDS/LDSM -> consumer
// distance (each batch issued its 2 LDS.128 then used them one instruction later, and 4 mma right
// after their ldm_x4). Now the four batches of a 256-k pair (A/0, A/1, B/0, B/1) run through a
// 1-batch-deep software pipeline:
//   * the 4 LDS.128 + 16 deq_pair of batch i+1 are issued *before* the 16 mma of batch i, so the
//     decoded weights get 16 mma of latency cover;
//   * all 8 ldm_x4 of batch i are issued before its first mma (k-step 0's LDSM is covered by the
//     other 7), and the mma are emitted (mt,nt) = (0,0),(0,1),(1,0),(1,1) so consecutive mma never
//     hit the same accumulator;
//   * both chunks' scale __ldg are hoisted to the top of the pair.
// k order, the ga/gb split, deq_pair, the fmaf(sx, ga+gb, acc) fold, the layouts, the tiling, the
// stage schedule and the epilogue are bit-identical to round 9.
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
    // shared read bases for this warp's two weight tiles (stage 0 and stage 2)
    const unsigned char* wpA0 = wsm + (2 * warp) * TB + gr * 16;
    const unsigned char* wpA2 = wpA0 + 2 * WSB;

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
    // One k16 step's A fragments: 2 ldmatrix.x4 (m-tile 0 and m-tile 1).  The A fragments are
    // double buffered *per k16 step* (slot = step & 1), so every (m-tile, k-step) ldmatrix.x4 is
    // issued exactly once and its result is consumed a couple of instructions later (no room and
    // no reason for ptxas to re-issue it, which is what round 11's 32-register afr[] provoked).
    auto ldsmN = [&](unsigned int abo, unsigned int (&a)[2][4]) {
        ldm_x4(a[0], abo);
        ldm_x4(a[1], abo + 16 * XS * 2);
    };
    // the 4 mma of one k16 step in (mt,nt) = (0,0),(0,1),(1,0),(1,1) rotation, exactly the
    // operand/index pattern of round 11's mma_batch for the same ks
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

    unsigned int xrd = 0;          // x stage offset read by this pair  (gp % 3) * XSB
    unsigned int xwr = XSB;        // x stage offset written for the next pair

    // A pair = chunk A (x half offset 0, weight stage (2gp)&3) + chunk B (offset 256 B, stage
    // (2gp+1)&3), split into 4 batches of 4 k-steps: (A,0) (A,1) (B,0) (B,1).  One-batch-deep
    // software pipeline: batch i+1's LDS.128 is issued before batch i's mma, and batch i's 8
    // ldmatrix.x4 are issued before its first mma, so no shared load is used by the next
    // instruction.  Purely a reorder of independent instructions: the k order, the ga/gb split,
    // deq_pair and the fold expression are unchanged.
    uint4 qbuf[2][4];
    unsigned int bdec[2][4][2];
    unsigned int a0[2][4], a1[2][4];

#pragma unroll 1
    for (int gp = 0; gp < npair; ++gp) {
        const int par = gp & 1;
        cp_wait<1>();          // group 2gp-2 complete: x for this pair, weights up to chunk 2gp+1
        __syncthreads();       // the x stage refilled below was last read at pair gp-2
        if (gp + 1 < npair) {
            issue_x(xsrc, xdst0 + xwr);
            issue_w(wsrc, par ? wd1 : wd3);          // chunk 2gp+3 -> stage (2gp+3)&3
        }
        cp_commit();

        const unsigned char* wsA = par ? wpA2 : wpA0;                   // stage (2gp)&3
        const unsigned int aboA = ab + xrd;                             // chunk A: x half offset 0

        // both chunks' scales hoisted to the top of the pair: the two LDG per chunk are never
        // on the critical path of a fold any more.
        const float2 fA0 = __half22float2(__ldg(reinterpret_cast<const __half2*>(sp)));
        const float2 fA1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(sp + 8)));
        const float2 fB0 = __half22float2(__ldg(reinterpret_cast<const __half2*>(sp + n)));
        const float2 fB1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(sp + n + 8)));
        const float sxA[2] = {fA0.x, fA1.x}, syA[2] = {fA0.y, fA1.y};
        const float sxB[2] = {fB0.x, fB1.x}, syB[2] = {fB0.y, fB1.y};
        sp += 2 * n;

        load_w(wsA, qbuf[0]);                       // batch 0 = chunk A, k-steps 0..3

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int cur = i & 1;
            const unsigned int abo = aboA + (unsigned int)((i >> 1) * 256 + (i & 1) * 128);
            // k-steps 4i and 4i+1.  At a batch start slot 0 holds step 4i-2 and slot 1 holds step
            // 4i-1, both already consumed, so refilling them here is free of any WAR hazard.
            ldsmN(abo,       a0);
            ldsmN(abo + 32u, a1);
            deq_w(qbuf[cur], bdec);                 // consumes the LDS.128 issued one batch ago
            if (i + 1 < 4) {                        // issue the next batch's LDS.128
                const int i1 = i + 1;
                load_w(wsA + (i1 >> 1) * WSB + (i1 & 1) * 256, qbuf[cur ^ 1]);
            }
            // k-steps 4i+2 and 4i+3 refill the slot their predecessor just released, so each LDSM
            // is issued once and still has 4 mma of cover.
            if (i < 2) {
                mma_step(a0, bdec, 0, ga); ldsmN(abo + 64u, a0);
                mma_step(a1, bdec, 1, ga); ldsmN(abo + 96u, a1);
                mma_step(a0, bdec, 2, ga);
                mma_step(a1, bdec, 3, ga);
            } else {
                mma_step(a0, bdec, 0, gb); ldsmN(abo + 64u, a0);
                mma_step(a1, bdec, 1, gb); ldsmN(abo + 96u, a1);
                mma_step(a0, bdec, 2, gb);
                mma_step(a1, bdec, 3, gb);
            }
            if (i == 1) {
                fold(sxA, syA);
                // mid-pair weight prefetch: chunk 2gp+4 -> stage (2gp)&3, i.e. over the stage chunk A
                // just read; every lane must be done reading it -> __syncwarp() first (round 9 fix)
                __syncwarp();
                if (gp + 2 < npair) issue_w(wsrc + wstride, (par ? wd2 : wd0));
                cp_commit();
            }
            if (i == 3) fold(sxB, syB);
        }

        // ---- rotate the stage offsets and the global pointers
        wsrc += 2 * wstride;
        xsrc += KBUF;
        xrd += XSB; if (xrd >= XBYTES) xrd -= XBYTES;
        xwr += XSB; if (xwr >= XBYTES) xwr -= XBYTES;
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
