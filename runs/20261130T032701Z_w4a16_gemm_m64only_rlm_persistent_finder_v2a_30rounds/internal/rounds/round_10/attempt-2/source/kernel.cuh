
// W4A16 GEMM for m=64, n=11008, k=4096 (FP16 x, int4 weights, one FP16 scale per 128 k).
// Only this file is editable.
//
// Round 10 (built on round 9): split k in two so every SM runs two warps-rich blocks.
//   * grid (ceil(n/160), m/32, 2); blockIdx.z picks the k half [kh*2048, kh*2048+2048) =
//     16 chunks of 128, so the same 160 columns are covered by two independent blocks
//     (2 x 10 warps per SM, own barrier, own copy stream). Weight DRAM traffic is unchanged,
//     x is read twice but stays in L2.
//   * shared (all dynamic, 48,128 B, two blocks per SM): x = 2 stages of 128 k, row stride 136
//     halves (17,408 B); weights = 3 warp-private stages (30,720 B).
//   * pipeline, one barrier per chunk and two commit groups per chunk (x, then weights):
//       prologue commits chunk 0 weights, chunk 0 x, chunk 1 weights;
//       iteration g: cp_wait<1> (completes chunk g's x and chunk g's weights), __syncthreads,
//       prefetch chunk g+1 x into stage (g+1)&1 and chunk g+2 weights into stage (g+2)%3
//       (both stages were last read at iteration g-1, i.e. before the barrier), commit, compute
//       chunk g from x stage g&1 / weight stage g%3.  No stage is ever rewritten while it is
//       being read, so no warp-level ordering trick is needed.
//   * single accumulator set gacc[2][2][4], zeroed per chunk (4 HMMA chains of depth 8), so
//     __launch_bounds__(320,2) fits in <= 102 registers.
//   * the two k halves are combined with half2 atomics into a y that launch_ zeroes first.
// prepare_w4a16_weights, deq_pair, the mma/epilogue mapping and the fp32 per-128-k scale fold
// are unchanged from round 9.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k

namespace w4g {

constexpr int BM      = 32;                 // rows per block
constexpr int CT      = 160;                // columns per block (10 warps x 16)
constexpr int NTHREAD = 320;                // 10 warps
constexpr int XS      = 136;                // padded shared row stride (halves), 128 k per stage
constexpr int XSTG    = 2;                  // x stages
constexpr int XSB     = BM * XS * 2;        // 8704 bytes per x stage
constexpr int XBYTES  = XSTG * XSB;         // 17408 bytes of staged x
constexpr int KC      = 128;                // k halves per chunk / x stage
constexpr int TC      = 8;                  // columns per weight tile
constexpr int TB      = 512;                // bytes of one chunk of one weight tile
constexpr int NTB     = CT / TC;            // 20 weight tiles per block
constexpr int WSB     = NTB * TB;           // 10240 bytes per weight stage
constexpr int WSTG    = 3;                  // weight stages (warp-private)
constexpr int WSMEM   = WSTG * WSB;         // 30720 bytes
constexpr int DYN     = XBYTES + WSMEM;     // 48128 bytes of dynamic shared (no opt-in needed)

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

__global__ __launch_bounds__(NTHREAD, 2) void w4a16_gemm_kernel(const __half* __restrict__ x,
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
    const int nch    = k >> 7;                       // 128-k chunks, globally
    const int gcnt   = nch >> 1;                     // 16 chunks per block (k split in two)
    const int kh     = blockIdx.z;                   // k half
    const int g0     = kh * gcnt;                    // first GLOBAL chunk of this block

    // ---- hoisted shared bases -------------------------------------------------
    const unsigned int xsb = smem_u32(xs);
    const unsigned int wsb = smem_u32(wsm);

    // x copy: threads 0..255 copy two fixed 16 B items (rows xr and xr+16, column xc)
    const bool xcopy = (tid < 256);
    const int  xr = tid >> 4;                        // 0..15
    const int  xc = (tid & 15) * 8;                  // half column 0..120
    const unsigned int xdst = xsb + (unsigned int)(xr * (XS * 2) + xc * 2);
    const std::size_t xrow = (std::size_t)16 * (std::size_t)k;      // 16 rows of x
    const __half* xsrc = x + (std::size_t)(rowB + xr) * (std::size_t)k + (std::size_t)(g0 * KC + xc);

    // ldmatrix address (matrix rows are 8 consecutive x-rows, 8 halves each)
    const int lrow = 8 * ((lane >> 3) & 1) + (lane & 7);
    const int lcol = 8 * (lane >> 4);
    const unsigned int ab = smem_u32(xs + lrow * XS + lcol);

    // weights: this warp owns tiles 20*bx + 2w and +2w+1, 2 x 16 B per lane
    const int wslot = 2 * warp + (lane >> 4);
    const int woff  = (lane & 15) * 16;
    const int wti   = min((int)blockIdx.x * NTB + wslot, ntiles - 1);   // clamp for the last block
    const std::size_t wstride = (std::size_t)ntiles * TB;               // one 128-k group
    const char* wp   = reinterpret_cast<const char*>(packed_w) + (std::size_t)wti * TB + woff +
                       (std::size_t)g0 * wstride;
    const unsigned int wlane = (unsigned int)(wslot * TB + woff);
    const unsigned int wd0 = wsb + wlane;
    // shared read bases for this warp's two weight tiles (stage 0 / stage 1 / stage 2)
    const unsigned char* ws0 = wsm + (2 * warp) * TB + gr * 16;

    const __half* sp = packed_s + (std::size_t)g0 * ns + csb + 2 * mi;   // advanced by n per chunk

    float acc[2][2][4], gacc[2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) { acc[mt][nt][i] = 0.f; gacc[mt][nt][i] = 0.f; }

    // one 128-k stage of x (threads 0..255: rows xr and xr+16) into the stage at `d`
    auto issue_x = [&](const __half* s, unsigned int d) {
        if (xcopy) {
            cp_async16(d, s);
            cp_async16(d + 16 * XS * 2, s + xrow);
        }
    };
    // this warp's two weight tiles of one chunk into the stage at `d`
    auto issue_w = [&](const char* s, unsigned int d) {
        cp_async16(d, s);
        cp_async16(d + 256, s + 256);
    };
    // four k16 steps (t = 0: k-steps 0..3, t = 1: 4..7) into one accumulator set
    auto batch = [&](const int t, unsigned int abo, const unsigned char* ws, float (&G)[2][2][4]) {
        const int sh = 4 * mi;
        const uint4 q0a = *reinterpret_cast<const uint4*>(ws + (2 * t) * 128);      // k16 4t, 4t+1
        const uint4 q0b = *reinterpret_cast<const uint4*>(ws + (2 * t + 1) * 128);  // k16 4t+2, 4t+3
        const uint4 q1a = *reinterpret_cast<const uint4*>(ws + TB + (2 * t) * 128);
        const uint4 q1b = *reinterpret_cast<const uint4*>(ws + TB + (2 * t + 1) * 128);
        unsigned int b[2][4][2];
        b[0][0][0] = deq_pair(q0a.x >> sh); b[0][0][1] = deq_pair(q0a.y >> sh);
        b[0][1][0] = deq_pair(q0a.z >> sh); b[0][1][1] = deq_pair(q0a.w >> sh);
        b[0][2][0] = deq_pair(q0b.x >> sh); b[0][2][1] = deq_pair(q0b.y >> sh);
        b[0][3][0] = deq_pair(q0b.z >> sh); b[0][3][1] = deq_pair(q0b.w >> sh);
        b[1][0][0] = deq_pair(q1a.x >> sh); b[1][0][1] = deq_pair(q1a.y >> sh);
        b[1][1][0] = deq_pair(q1a.z >> sh); b[1][1][1] = deq_pair(q1a.w >> sh);
        b[1][2][0] = deq_pair(q1b.x >> sh); b[1][2][1] = deq_pair(q1b.y >> sh);
        b[1][3][0] = deq_pair(q1b.z >> sh); b[1][3][1] = deq_pair(q1b.w >> sh);
        unsigned int a0[4], a1[4];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const unsigned int addr = abo + (unsigned int)(32 * ks);
            ldm_x4(a0, addr);
            ldm_x4(a1, addr + 16 * XS * 2);
            mma16816(G[0][0], a0, b[0][ks]);
            mma16816(G[0][1], a0, b[1][ks]);
            mma16816(G[1][0], a1, b[0][ks]);
            mma16816(G[1][1], a1, b[1][ks]);
        }
    };
    // fold one 128-k group with its fp32 scale into the running accumulators, then reset it
    auto fold = [&](const float (&sx)[2], const float (&sy)[2]) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                acc[mt][nt][0] = fmaf(sx[nt], gacc[mt][nt][0], acc[mt][nt][0]);
                acc[mt][nt][1] = fmaf(sy[nt], gacc[mt][nt][1], acc[mt][nt][1]);
                acc[mt][nt][2] = fmaf(sx[nt], gacc[mt][nt][2], acc[mt][nt][2]);
                acc[mt][nt][3] = fmaf(sy[nt], gacc[mt][nt][3], acc[mt][nt][3]);
#pragma unroll
                for (int i = 0; i < 4; ++i) gacc[mt][nt][i] = 0.f;
            }
    };

    // ---- prologue: chunk 0 weights, chunk 0 x, chunk 1 weights (three commit groups) ----
    if (gcnt > 0) issue_w(wp, wd0);
    cp_commit();
    if (gcnt > 0) issue_x(xsrc, xdst);
    cp_commit();
    if (gcnt > 1) issue_w(wp + wstride, wd0 + WSB);
    cp_commit();

    const __half* xpf = xsrc + KC;          // x of chunk g+1
    const char*   wpf = wp + 2 * wstride;   // weights of chunk g+2

#pragma unroll 1
    for (int g = 0; g < gcnt; ++g) {
        // pending: [weights g, x g, weights g+1] -> the first two complete, x/weights of chunk g are in
        cp_wait<1>();
        __syncthreads();       // makes them visible to every warp and orders the stage refills below
        // ---- prefetch into the stages that iteration g-1 finished reading (before the barrier) ----
        if (g + 1 < gcnt) issue_x(xpf, xdst + (unsigned int)(((g + 1) & 1) * XSB));
        cp_commit();
        if (g + 2 < gcnt) issue_w(wpf, wd0 + (unsigned int)(((g + 2) % 3) * WSB));
        cp_commit();
        // ---- compute chunk g: x stage g&1, weight stage g%3 ----
        const unsigned char* ws = ws0 + (g % 3) * WSB;
        const unsigned int  abo = ab + (unsigned int)((g & 1) * XSB);
        const float2 f0 = __half22float2(__ldg(reinterpret_cast<const __half2*>(sp)));
        const float2 f1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(sp + 8)));
        const float sx[2] = {f0.x, f1.x};
        const float sy[2] = {f0.y, f1.y};
        batch(0, abo, ws, gacc);
        batch(1, abo + 128, ws, gacc);
        fold(sx, sy);
        sp += ns;
        xpf += KC;
        wpf += wstride;
    }

    // ---- epilogue: c0/c1 -> row gr, c2/c3 -> row gr+8, columns 2m, 2m+1; k halves add in y ----
    if (okW) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const std::size_t r_lo = (std::size_t)(rowB + 16 * mt + gr) * ns;
            const std::size_t r_hi = r_lo + 8 * ns;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const std::size_t cc = (std::size_t)(colBase + 8 * nt + 2 * mi);
                atomicAdd(reinterpret_cast<__half2*>(y + r_lo + cc),
                          __floats2half2_rn(acc[mt][nt][0], acc[mt][nt][1]));
                atomicAdd(reinterpret_cast<__half2*>(y + r_hi + cc),
                          __floats2half2_rn(acc[mt][nt][2], acc[mt][nt][3]));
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
    // the two k halves add into y, so it must start at zero (1.4 MB, once per call)
    cudaMemsetAsync(y, 0, (std::size_t)m * (std::size_t)n * sizeof(__half), stream);
    // 2 x stages (17.4 KB) + 3 warp-private weight stages (30.7 KB) = 48.1 KB of dynamic shared,
    // below the 48 KB static limit, so two blocks per SM (20 warps) need no opt-in.
    const dim3 grid((n + w4g::CT - 1) / w4g::CT, (m + w4g::BM - 1) / w4g::BM, 2);
    w4g::w4a16_gemm_kernel<<<grid, w4g::NTHREAD, w4g::DYN, stream>>>(x, packed_w, packed_s, y, n, k);
}
