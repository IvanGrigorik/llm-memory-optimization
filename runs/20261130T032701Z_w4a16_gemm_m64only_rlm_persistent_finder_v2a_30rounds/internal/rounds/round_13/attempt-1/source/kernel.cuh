// W4A16 GEMM for m=64, n=11008, k=4096 (FP16 x, int4 weights, one FP16 scale per 128 k).
// Only this file is editable.
//
// Round 13 (from round 11): 640 threads / 20 warps per block, one block per SM, to double the
// resident warps (9.9 -> ~20) and cover the ~10.6 cycles of stall per issued instruction.
// The block tile is unchanged (32 rows x 160 columns, grid(ceil(n/160),2) = 138 blocks); each
// warp now owns 32 rows x 8 columns = 2 m-tiles x 1 n-tile, so acc/ga/gb are [2][4] (24 regs
// instead of 48) and the block's whole 10 KB weight chunk is staged with ONE cp.async per thread
// (warp w stages tile 20*bx + w = exactly the 512 B slot that same warp reads).
// Everything else is round 11's instruction diet: 1-batch-deep weight pipeline (4 LDS.128 per
// batch issued one batch early), A fragments double buffered per k16 step (16 regs, every LDSM
// issued exactly once), 4-k-step dequant batches, per-128-k fp32 fold, deq_pair, the packed
// layouts, the stage schedule (cp_wait<1>, one commit group per chunk, __syncwarp() before the
// mid-pair weight prefetch) and the epilogue mapping.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k

namespace w4g {

constexpr int BM      = 32;                 // rows per block
constexpr int CT      = 160;                // columns per block (20 warps x 8)
constexpr int NTHREAD = 640;                // 20 warps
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

    const int rowB    = blockIdx.y * BM;
    const int colBase = blockIdx.x * CT + TC * warp;   // this warp's 8 columns
    const std::size_t ns = (std::size_t)n;
    const bool okW = (colBase + TC <= n);
    const int  csb = okW ? colBase : 0;                // safe column base for predicated warps

    const int ntiles = n >> 3;
    const int nch    = k >> 7;                         // 128-k chunks
    const int npair  = nch >> 1;                       // pairs of chunks (one x stage each)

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

    // ldmatrix address (matrix rows are 8 consecutive x-rows, 8 halves each)
    const int lrow = 8 * ((lane >> 3) & 1) + (lane & 7);
    const int lcol = 8 * (lane >> 4);
    const unsigned int ab = smem_u32(xs + lrow * XS + lcol);

    // weights: this warp owns tile 20*bx + warp (its own 512 B slot, 1 x 16 B per lane)
    const int wti = min((int)blockIdx.x * NTB + warp, ntiles - 1);   // clamp for the last block
    const std::size_t wstride = (std::size_t)ntiles * TB;            // one 128-k group
    const char* wp   = reinterpret_cast<const char*>(packed_w) + (std::size_t)wti * TB + (std::size_t)(lane * 16);
    const char* wsrc = wp + 3 * wstride;   // next chunk to prefetch (+2 chunks per pair)
    const unsigned int wlane = (unsigned int)(warp * TB + lane * 16);
    const unsigned int wd0 = wsb + wlane;
    const unsigned int wd1 = wd0 + WSB;
    const unsigned int wd2 = wd0 + 2 * WSB;
    const unsigned int wd3 = wd0 + 3 * WSB;
    // shared read bases for this warp's weight tile (stage 0 and stage 2)
    const unsigned char* wpA0 = wsm + warp * TB + gr * 16;
    const unsigned char* wpA2 = wpA0 + 2 * WSB;

    const __half* sp = packed_s + csb + 2 * mi;   // advanced by 2n per pair

    float acc[2][4], ga[2][4], gb[2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[mt][i] = 0.f; ga[mt][i] = 0.f; gb[mt][i] = 0.f; }

    // 256-k unit of x (pair `p` = chunks 2p, 2p+1) into the stage at offset `dst`
    auto issue_x = [&](const __half* src, unsigned int dst) {
        if (xcopy) {
            cp_async16(dst, src);
            cp_async16(dst + 16 * XS * 2, src + k16r);
        }
    };
    // this warp's weight tile of one chunk into the stage at `d` (one cp.async per thread)
    auto issue_w = [&](const char* s, unsigned int d) { cp_async16(d, s); };
    // one batch = 4 k16 steps of one chunk: 2 uint4 (4 words = 4 k16 steps of this lane's column)
    auto load_w = [&](const unsigned char* ws, uint4 (&q)[2]) {
        q[0] = *reinterpret_cast<const uint4*>(ws);          // k16 4t,   4t+1
        q[1] = *reinterpret_cast<const uint4*>(ws + 128);    // k16 4t+2, 4t+3
    };
    auto deq_w = [&](const uint4 (&q)[2], unsigned int (&b)[4][2]) {
        const int sh = 4 * mi;
        b[0][0] = deq_pair(q[0].x >> sh); b[0][1] = deq_pair(q[0].y >> sh);
        b[1][0] = deq_pair(q[0].z >> sh); b[1][1] = deq_pair(q[0].w >> sh);
        b[2][0] = deq_pair(q[1].x >> sh); b[2][1] = deq_pair(q[1].y >> sh);
        b[3][0] = deq_pair(q[1].z >> sh); b[3][1] = deq_pair(q[1].w >> sh);
    };
    // fold one 128-k group with its fp32 scale and reset its accumulator
    auto fold = [&](const float2 sc, float (&G)[2][4]) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            acc[mt][0] = fmaf(sc.x, G[mt][0], acc[mt][0]);
            acc[mt][1] = fmaf(sc.y, G[mt][1], acc[mt][1]);
            acc[mt][2] = fmaf(sc.x, G[mt][2], acc[mt][2]);
            acc[mt][3] = fmaf(sc.y, G[mt][3], acc[mt][3]);
            G[mt][0] = 0.f; G[mt][1] = 0.f; G[mt][2] = 0.f; G[mt][3] = 0.f;
        }
    };

    // ---- prologue: weight chunks 0..2 and x pair 0, one commit group each -------------
    if (nch > 0) { issue_w(wp, wd0); issue_x(xsrc - KBUF, xdst0); }
    cp_commit();
    if (nch > 1) issue_w(wp + wstride, wd1);
    cp_commit();
    if (nch > 2) issue_w(wp + 2 * wstride, wd2);
    cp_commit();

    unsigned int xrd = 0;          // x stage offset read by this pair  (gp % 3) * XSB
    unsigned int xwr = XSB;        // x stage offset written for the next pair

    // A pair = chunk A (x half offset 0, weight stage (2gp)&3) + chunk B (offset 256 B, stage
    // (2gp+1)&3), split into 4 batches of 4 k16 steps: (A,0) (A,1) (B,0) (B,1).  The next
    // batch's 2 LDS.128 are issued before the current batch's dequantise, and the A fragments
    // are double buffered per k16 step (each LDSM issued once, 4 mma of cover for the refill).
    uint4 qbuf[2][2];
    unsigned int bdec[4][2];
    unsigned int afr[2][2][4];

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

        // both chunks' scales hoisted to the top of the pair
        const float2 fA = __half22float2(__ldg(reinterpret_cast<const __half2*>(sp)));
        const float2 fB = __half22float2(__ldg(reinterpret_cast<const __half2*>(sp + n)));
        sp += 2 * n;

        load_w(wsA, qbuf[0]);                       // batch 0 = chunk A, k-steps 0..3

#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int cur = i & 1;
            if (i + 1 < 4) {                        // issue the next batch's LDS.128 first
                const int i1 = i + 1;
                load_w(wsA + (i1 >> 1) * WSB + (i1 & 1) * 256, qbuf[cur ^ 1]);
            }
            const unsigned int abo = aboA + (unsigned int)((i >> 1) * 256 + (i & 1) * 128);
            ldm_x4(afr[0][0], abo);                 // rows 0..15,  k16 step 0
            ldm_x4(afr[0][1], abo + 16 * XS * 2);   // rows 16..31, k16 step 0
            deq_w(qbuf[cur], bdec);                 // consumes the LDS.128 issued one batch ago
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int slot = ks & 1;
                if (ks + 1 < 4) {                   // refill the slot the previous mma released
                    const unsigned int na = abo + (unsigned int)(32 * (ks + 1));
                    ldm_x4(afr[slot ^ 1][0], na);
                    ldm_x4(afr[slot ^ 1][1], na + 16 * XS * 2);
                }
                if (i < 2) {
                    mma16816(ga[0], afr[slot][0], bdec[ks]);
                    mma16816(ga[1], afr[slot][1], bdec[ks]);
                } else {
                    mma16816(gb[0], afr[slot][0], bdec[ks]);
                    mma16816(gb[1], afr[slot][1], bdec[ks]);
                }
            }
            if (i == 1) {
                fold(fA, ga);
                // mid-pair weight prefetch: chunk 2gp+4 -> stage (2gp)&3, i.e. over the stage chunk A
                // just read; every lane must be done reading it -> __syncwarp() first
                __syncwarp();
                if (gp + 2 < npair) issue_w(wsrc + wstride, (par ? wd2 : wd0));
                cp_commit();
            }
            if (i == 3) fold(fB, gb);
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
            const std::size_t cc = (std::size_t)(colBase + 2 * mi);
            *reinterpret_cast<__half2*>(y + r_lo + cc) = __floats2half2_rn(acc[mt][0], acc[mt][1]);
            *reinterpret_cast<__half2*>(y + r_hi + cc) = __floats2half2_rn(acc[mt][2], acc[mt][3]);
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
