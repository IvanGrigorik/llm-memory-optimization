// W4A16 GEMM for m=64, n=11008, k=4096 (FP16 x, int4 weights, one FP16 scale per 128 k).
// Only this file is editable.
//
// Round 14 (from round 13): 16-column warp tiles.  Block tile, grid, thread count and x staging
// are unchanged (32 rows x 160 columns, grid(ceil(n/160),2) = 138 blocks, 640 threads / 20 warps,
// xs[3][32][264] in 256-k units).  The 20 warps are now 2 row groups x 10 column groups: warp w
// owns 16 rows x 16 columns = 1 m-tile x 2 n-tiles, so ONE ldmatrix.x4 feeds 2 mma (round 13's
// 8-column warp needed one LDSM per mma, and the shared-memory pipe became the top stall).
// The block's 20 weight slots are shared by the two row groups, so they are staged once: one
// cp.async per thread per chunk, slot = warp index, read by warps wg and wg+10.
// Both weight chunks of a 256-k pair are issued at the TOP of the pair (stages sA^2, sA^2+1 are
// not read during that pair), which removes round 13's mid-pair weight prefetch and its
// __syncwarp: one commit group per pair, cp_wait<0> (a full pair of compute covers each fetch).
// Everything else is round 11/12/13 arithmetic: A-fragment double buffer (every LDSM issued
// once), weight LDS.128 one sub-batch ahead, dequant in 2-k16-step batches, per-128-k fp32 fold,
// deq_pair, nibble-pair layout, epilogue mapping.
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

__device__ __forceinline__ void mma16816(float (&d)[4], const unsigned int (&a)[4], const unsigned int (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// one A fragment, both n-tiles: 2 mma
__device__ __forceinline__ void two_mma(float (&d)[2][4], const unsigned int (&a)[4],
                                        const unsigned int (&b)[2][2]) {
    mma16816(d[0], a, b[0]);
    mma16816(d[1], a, b[1]);
}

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
    if (nch > 0) { issue_w(wp, wd0); issue_x(xsrc - KBUF, xdst0); }
    if (nch > 1) issue_w(wp + wstride, wd1);
    cp_commit();

    unsigned int xrd = 0;          // x stage offset read by this pair  (gp % 3) * XSB
    unsigned int xwr = XSB;        // x stage offset written for the next pair

    // A pair = chunk A (x half offset 0, weight stage (2gp)&3) + chunk B (offset 256 B, stage
    // (2gp+1)&3), split into 8 sub-batches of 2 k16 steps.  A sub-batch = 2 LDS.128 (one uint4
    // per n-tile, 2 k16 steps each) + 8 deq_pair + 2 LDSM + 4 mma.  The weight LDS of sub-batch
    // s+1 is issued at the top of sub-batch s; the A fragments are double buffered per k16 step
    // so every LDSM is issued exactly once.
    uint4 qb[2][2];                 // [buffer][n-tile]
    unsigned int b0[2][2], b1[2][2];  // [n-tile][word] for the two steps of a sub-batch
    unsigned int afr[2][4];         // [A slot][fragment reg]

#pragma unroll 1
    for (int gp = 0; gp < npair; ++gp) {
        const int par = gp & 1;
        cp_wait<0>();          // x for this pair + weight chunks 2gp, 2gp+1 complete
        __syncthreads();       // the stages refilled below were last read before this barrier
        if (gp + 1 < npair) {
            issue_x(xsrc, xdst0 + xwr);
            issue_w(wsrc, par ? wd0 : wd2);              // chunk 2gp+2 -> stage (2gp+2)&3
            issue_w(wsrc + wstride, par ? wd1 : wd3);    // chunk 2gp+3 -> stage (2gp+3)&3
        }
        cp_commit();

        const unsigned char* wsA = ws0 + (par ? 2 * WSB : 0);   // stage (2gp)&3
        const unsigned int aboA = ab + xrd;                     // chunk A: x half offset 0

        float2 sA[2], sB[2];       // per n-tile fp32 scales of the two chunks
        sA[0] = __half22float2(__ldg(reinterpret_cast<const __half2*>(sp)));
        sA[1] = __half22float2(__ldg(reinterpret_cast<const __half2*>(sp + 8)));
        sB[0] = __half22float2(__ldg(reinterpret_cast<const __half2*>(sp + n)));
        sB[1] = __half22float2(__ldg(reinterpret_cast<const __half2*>(sp + n + 8)));
        sp += 2 * n;

        // first sub-batch of chunk A, and the A fragment of step 0
        qb[0][0] = *reinterpret_cast<const uint4*>(wsA);
        qb[0][1] = *reinterpret_cast<const uint4*>(wsA + TB);
        ldm_x4(afr[0], aboA);

#pragma unroll
        for (int sb = 0; sb < 8; ++sb) {
            const int cur = sb & 1;
            const unsigned int abo = aboA + (unsigned int)((sb >> 2) * 256 + (sb & 3) * 64);
            if (sb < 7) {                                  // one sub-batch of LDS.128 lookahead
                const unsigned char* wn = wsA + ((sb + 1) >> 2) * WSB + ((sb + 1) & 3) * 128;
                qb[cur ^ 1][0] = *reinterpret_cast<const uint4*>(wn);
                qb[cur ^ 1][1] = *reinterpret_cast<const uint4*>(wn + TB);
            }
            const int sh = 4 * mi;
            b0[0][0] = deq_pair(qb[cur][0].x >> sh); b0[0][1] = deq_pair(qb[cur][0].y >> sh);
            b0[1][0] = deq_pair(qb[cur][1].x >> sh); b0[1][1] = deq_pair(qb[cur][1].y >> sh);
            b1[0][0] = deq_pair(qb[cur][0].z >> sh); b1[0][1] = deq_pair(qb[cur][0].w >> sh);
            b1[1][0] = deq_pair(qb[cur][1].z >> sh); b1[1][1] = deq_pair(qb[cur][1].w >> sh);
            float (&G)[2][4] = (sb < 4) ? ga : gb;
            ldm_x4(afr[1], abo + 32);                      // A of step 2s+1 (slot 1)
            two_mma(G, afr[0], b0);                        // step 2s
            if (sb < 7) ldm_x4(afr[0], abo + 64);          // A of step 2s+2 (slot 0)
            two_mma(G, afr[1], b1);                        // step 2s+1
            if (sb == 3) fold(sA, ga);
            if (sb == 7) fold(sB, gb);
        }

        // ---- rotate the stage offsets and the global pointers
        wsrc += 2 * wstride;
        xsrc += KBUF;
        xrd += XSB; if (xrd >= XBYTES) xrd -= XBYTES;
        xwr += XSB; if (xwr >= XBYTES) xwr -= XBYTES;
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
