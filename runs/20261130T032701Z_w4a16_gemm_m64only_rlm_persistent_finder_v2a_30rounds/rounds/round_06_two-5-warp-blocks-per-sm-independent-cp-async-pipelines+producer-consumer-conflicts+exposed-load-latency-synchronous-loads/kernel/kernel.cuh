
// W4A16 GEMM for m=64, n=11008, k=4096 (FP16 x, int4 weights, one FP16 scale per 128 k).
// Only this file is editable.
//
// Round 6: same warp tile and inner loop as round 5, but the work is split into TWO
// 5-warp blocks per SM so that one block's barrier / cp.async wait overlaps the other
// block's copies and mma.
//   * packed_w layout unchanged (16 B per (column, k-step pair)):
//       byte offset = ((gg*ntiles + ti)*512) + t2*128 + gr*16
//   * main kernel: 160 threads / 5 warps, block 32 rows x 80 cols, grid (ceil(n/80), 2)
//     = 138 x 2 = 276 blocks.  Warp = 32 rows x 16 cols = 2 m-tiles x 2 n-tiles
//     (4 mma per k16 step, 32 per 128-k chunk).
//   * 3-stage cp.async pipeline (x 3 x 8704 B static + weights 3 x 5120 B dynamic
//     = 40.5 KB per block, two blocks fit in the 100 KB/SM), cp_wait<1>, one commit
//     group per chunk.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k

namespace w4g {

constexpr int BM      = 32;                 // rows per block
constexpr int CT      = 80;                 // columns per block (5 warps x 16)
constexpr int NTHREAD = 160;                // 5 warps
constexpr int STAGES  = 3;                  // cp.async depth (x and weights), 2 in flight
constexpr int XS      = 136;                // padded shared row stride (halves)
constexpr int KBUF    = 128;                // k per pipeline stage
constexpr int SBYTES  = BM * XS * 2;        // 8704 bytes per x stage
constexpr int TC      = 8;                  // columns per weight tile
constexpr int TB      = 512;                // bytes of one chunk of one weight tile
constexpr int NTB     = CT / TC;            // 10 weight tiles per block
constexpr int WSB     = NTB * TB;           // 5120 bytes per weight stage
constexpr int WSMEM   = STAGES * WSB;       // 15360 bytes of dynamic shared memory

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
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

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

// one k16 step: two A fragments (m-tiles 16 rows apart), two n-tiles from four staged words
__device__ __forceinline__ void kstep(float (&gacc)[2][2][4], unsigned int (&a0)[4], unsigned int (&a1)[4],
                                      unsigned int w00, unsigned int w01, unsigned int w10, unsigned int w11,
                                      unsigned int aaddr, int m) {
    unsigned int b0[2], b1[2];
    ldm_x4(a0, aaddr);
    ldm_x4(a1, aaddr + 16 * XS * 2);
    b0[0] = deq_pair(w00 >> (4 * m));
    b0[1] = deq_pair(w01 >> (4 * m));
    b1[0] = deq_pair(w10 >> (4 * m));
    b1[1] = deq_pair(w11 >> (4 * m));
    mma16816(gacc[0][0], a0, b0);
    mma16816(gacc[0][1], a0, b1);
    mma16816(gacc[1][0], a1, b0);
    mma16816(gacc[1][1], a1, b1);
}

// ---------------------------------------------------------------- main kernel

__global__ __launch_bounds__(NTHREAD, 2) void w4a16_gemm_kernel(const __half* __restrict__ x,
                                                               const unsigned int* __restrict__ packed_w,
                                                               const __half* __restrict__ packed_s,
                                                               __half* __restrict__ y, int n, int k) {
    extern __shared__ __align__(16) unsigned char wsm[];   // WSMEM bytes of staged weights
    __shared__ __align__(16) __half xs[STAGES][BM][XS];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gr   = lane >> 2;   // 0..7  : mma row / B-fragment column
    const int m    = lane & 3;    // 0..3  : mma k-pair index
    const int cg   = warp;        // 0..4  : this warp's 16 columns

    const int rowB    = blockIdx.y * BM;
    const int colBase = blockIdx.x * CT + 16 * cg;
    const std::size_t ns = (std::size_t)n;
    const bool okW = (colBase + 16 <= n);
    const int  csb = okW ? colBase : 0;              // safe column base for predicated warps

    const int ntiles = n / 8;
    const int nch    = k / 128;

    // ---- x staging: 512 x 16 B per stage, 4 slots per thread in strides of 10 rows.
    //      Slot i = tid + 160*it covers row (tid>>4) + 10*it, column 8*(tid&15).
    const int r0 = tid >> 4;          // 0..9
    const int j0 = (tid & 15) * 8;    // 0..120
    const __half* px = x + (std::size_t)(rowB + r0) * k + j0;
    const unsigned int dx = smem_u32(&xs[0][r0][j0]);   // + it*10 rows, + stage*SBYTES

    // ---- weight staging: 320 x 16 B per stage, two per thread (tiles 10*bx + 0..9)
    const int wlo = min((int)blockIdx.x * NTB + (tid >> 5), ntiles - 1);        // clamp for the last block
    const int whi = min((int)blockIdx.x * NTB + 5 + (tid >> 5), ntiles - 1);
    const std::size_t wstride = (std::size_t)ntiles * TB;                       // one 128-k group
    const char* pw0 = reinterpret_cast<const char*>(packed_w) + (std::size_t)wlo * TB + (tid & 31) * 16;
    const char* pw1 = reinterpret_cast<const char*>(packed_w) + (std::size_t)whi * TB + (tid & 31) * 16;
    const unsigned int dw0 = smem_u32(wsm + tid * 16);
    const unsigned int dw1 = dw0 + 5 * TB;                                      // (tid + 160) * 16

    // ---- ldmatrix addresses (matrix rows are 8 consecutive x-rows, 8 halves each)
    const int lrow = 8 * ((lane >> 3) & 1) + (lane & 7);
    const int lcol = 8 * (lane >> 4);
    const unsigned int ab = smem_u32(&xs[0][lrow][lcol]);   // m-tile 0; m-tile 1 is +16 rows

    float acc[2][2][4], gacc[2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) { acc[mt][nt][i] = 0.f; gacc[mt][nt][i] = 0.f; }

    auto issue = [&](int g, int st) {   // one chunk of x (up to 4 x 16 B) + weights (2 x 16 B)
        const std::size_t gk = (std::size_t)g * KBUF;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int r = r0 + 10 * it;
            if (r < BM) cp_async16(dx + st * SBYTES + it * 10 * XS * 2, px + (std::size_t)it * 10 * k + gk);
        }
        cp_async16(dw0 + st * WSB, pw0 + (std::size_t)g * wstride);
        cp_async16(dw1 + st * WSB, pw1 + (std::size_t)g * wstride);
    };

    // ---- prologue: 2 chunks in flight, one commit group per chunk
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nch) issue(s, s);
        cp_commit();
    }

    int buf = 0;
#pragma unroll 1
    for (int gg = 0; gg < nch; ++gg) {
        cp_wait<STAGES - 2>();   // chunk gg has landed (both x and weights)
        __syncthreads();         // stage of chunk gg-1 is now free for reuse
        int nst = buf + STAGES - 1;      // stage of chunk gg-1: free after __syncthreads
        if (nst >= STAGES) nst -= STAGES;
        const int gn = gg + STAGES - 1;
        if (gn < nch) issue(gn, nst);
        cp_commit();

        const unsigned int abo = ab + (unsigned int)(buf * SBYTES);
        const unsigned char* ws = wsm + buf * WSB + (2 * cg) * TB + gr * 16;

        // fp32 scale for this 128-k group (half2 covers columns 2m, 2m+1)
        float sx[2], sy[2];
        {
            const std::size_t so = (std::size_t)gg * ns + csb + 2 * m;
            const float2 f0 = __half22float2(__ldg(reinterpret_cast<const __half2*>(packed_s + so)));
            const float2 f1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(packed_s + so + 8)));
            sx[0] = f0.x; sy[0] = f0.y; sx[1] = f1.x; sy[1] = f1.y;
        }

        unsigned int a0[4], a1[4];
        // 4 x 16 B shared reads per warp-chunk per n-tile: 8 distinct values, 4-lane broadcast
#pragma unroll
        for (int t2 = 0; t2 < 4; ++t2) {
            const uint4 q0 = *reinterpret_cast<const uint4*>(ws + t2 * 128);
            const uint4 q1 = *reinterpret_cast<const uint4*>(ws + TB + t2 * 128);
            kstep(gacc, a0, a1, q0.x, q0.y, q1.x, q1.y, abo + 64 * t2, m);        // k16 step 2*t2
            kstep(gacc, a0, a1, q0.z, q0.w, q1.z, q1.w, abo + 64 * t2 + 32, m);   // k16 step 2*t2+1
        }

        // fold the 128-k group with its fp32 scale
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

        buf += 1;                        // next chunk lives in the next stage, not in nst
        if (buf >= STAGES) buf = 0;
    }

    // ---- epilogue: c0/c1 -> row gr, c2/c3 -> row gr+8, columns 2m, 2m+1
    if (okW) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const std::size_t r_lo = (std::size_t)(rowB + 16 * mt + gr) * ns;
            const std::size_t r_hi = r_lo + 8 * ns;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const std::size_t cc = (std::size_t)(colBase + 8 * nt + 2 * m);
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
    // 25.5 KB static + 15 KB dynamic = 40.5 KB per block: two blocks per SM, no opt-in needed.
    const dim3 grid((n + w4g::CT - 1) / w4g::CT, 64 / w4g::BM);
    w4g::w4a16_gemm_kernel<<<grid, w4g::NTHREAD, w4g::WSMEM, stream>>>(x, packed_w, packed_s, y, n, k);
    (void)m;
}
