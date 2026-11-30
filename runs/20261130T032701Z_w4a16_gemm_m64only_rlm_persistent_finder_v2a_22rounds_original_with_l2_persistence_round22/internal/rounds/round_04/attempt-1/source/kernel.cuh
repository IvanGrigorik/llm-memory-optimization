// W4A16 GEMM for m=64, n=11008, k=4096 (FP16 x, int4 weights, one FP16 scale per 128 k).
// Only this file is editable.
//
// Round 4: the weight stream is staged through shared memory with cp.async, from a new
// 8-column-tile-contiguous layout, so the k loop holds no global load at all.
//   * packed_w byte offset = ((gg*ntiles + ti)*512) + t*64 + gr*8, holding 8 B = the two
//     nibble-pair words (k = gg*128+16t+0..7 and +8..15) of column ti*8+gr.  A block
//     streams its 20 tiles as 10 KB contiguous, a warp's request is 512 contiguous bytes.
//   * geometry unchanged from round 3: 640 threads / 20 warps, block 32 rows x 160 cols,
//     warp w -> rh = w>=10, cg = w-10*rh, 16x16 tile, ldmatrix.x4 + 2 mma per k16 step.
//   * weights and x both prefetch 2 chunks ahead (3 stages each, one commit group per
//     128-k chunk): cp_wait<1>, __syncthreads, issue chunk gg+2, commit, compute chunk gg.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k

namespace w4g {

constexpr int BM      = 32;                 // rows per block
constexpr int CT      = 160;                // columns per block (10 cg x 16)
constexpr int NTHREAD = 640;                // 20 warps
constexpr int STAGES  = 3;                  // cp.async pipeline depth for x
constexpr int WSTAGES = 3;                  // cp.async pipeline depth for weights
constexpr int XS      = 136;                // padded shared row stride (halves)
constexpr int KBUF    = 128;                // k per pipeline stage
constexpr int SBYTES  = BM * XS * 2;        // 8704 bytes per x stage
constexpr int TC      = 8;                  // columns per weight tile
constexpr int TB      = 512;                // bytes of one chunk of one weight tile
constexpr int NTB     = CT / TC;            // 20 weight tiles per block
constexpr int WSB     = NTB * TB;           // 10240 bytes per weight stage
constexpr int WSMEM   = WSTAGES * WSB;      // 30720 bytes of dynamic shared memory

// ---------------------------------------------------------------- repack (untimed)

// One thread per (t, gr) of one (tile, 128-k group): 64 threads write 512 contiguous bytes.
__global__ void repack_w_kernel(const unsigned int* __restrict__ qweight, unsigned int* __restrict__ packed_w,
                                int nw, int ntiles) {
    const int ti = blockIdx.x;              // 8-column tile
    const int gg = blockIdx.y;              // 128-k group
    const int t  = threadIdx.x >> 3;        // k16 step inside the group
    const int gr = threadIdx.x & 7;         // column inside the tile
    const unsigned int* src = qweight + (std::size_t)(ti * 8 + gr) * nw + gg * 16 + 2 * t;
    const unsigned int w0 = __ldg(src);     // k = gg*128 + 16t + 0..7
    const unsigned int w1 = __ldg(src + 1); // k = gg*128 + 16t + 8..15
    unsigned int o0 = 0u, o1 = 0u;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const unsigned int sh = (i & 1) ? (16u + 4u * (unsigned int)(i >> 1)) : (4u * (unsigned int)(i >> 1));
        o0 |= ((w0 >> (4 * i)) & 15u) << sh;
        o1 |= ((w1 >> (4 * i)) & 15u) << sh;
    }
    reinterpret_cast<uint2*>(packed_w)[(std::size_t)(gg * ntiles + ti) * 64 + t * 8 + gr] = make_uint2(o0, o1);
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

// one k16 step: A fragment from shared, both n-tiles dequantised from staged shared words
__device__ __forceinline__ void kstep(float (&gacc)[2][4], uint2 q0, uint2 q1, unsigned int aaddr, int m) {
    unsigned int a[4];
    unsigned int b0[2], b1[2];
    ldm_x4(a, aaddr);
    b0[0] = deq_pair(q0.x >> (4 * m));
    b0[1] = deq_pair(q0.y >> (4 * m));
    b1[0] = deq_pair(q1.x >> (4 * m));
    b1[1] = deq_pair(q1.y >> (4 * m));
    mma16816(gacc[0], a, b0);
    mma16816(gacc[1], a, b1);
}

// ---------------------------------------------------------------- main kernel

__global__ __launch_bounds__(NTHREAD, 1) void w4a16_gemm_kernel(const __half* __restrict__ x,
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

    const int rh = (warp >= 10) ? 1 : 0;
    const int cg = warp - 10 * rh;

    const int rowB    = blockIdx.y * BM;
    const int row0    = rowB + 16 * rh;              // this warp's first row
    const int colBase = blockIdx.x * CT + 16 * cg;   // this warp's first column
    const std::size_t ns = (std::size_t)n;
    const bool okW = (colBase + 16 <= n);
    const int  csb = okW ? colBase : 0;              // safe column base for predicated warps

    const int ntiles = n / 8;
    const int nch    = k / 128;

    // ---- x staging: threads 0..511 copy one 16 B chunk each per stage (32 rows x 128 halves)
    const bool stager = (tid < 512);
    const int  r0 = tid >> 4;          // 0..31
    const int  j0 = (tid & 15) * 8;    // 0..120
    const __half* pa = x + (std::size_t)(rowB + r0) * k + j0;
    const unsigned int da = smem_u32(&xs[0][r0][j0]);

    // ---- weight staging: warp copies tile 20*blockIdx.x + warp, lane copies 16 B
    const int wtile = min((int)blockIdx.x * NTB + warp, ntiles - 1);   // clamp for the last block
    const unsigned int wdst = smem_u32(wsm + tid * 16);
    const char* wsrc = reinterpret_cast<const char*>(packed_w) + (std::size_t)wtile * TB + lane * 16;
    const std::size_t wstride = (std::size_t)ntiles * TB;              // one 128-k group

    // ---- ldmatrix addresses (matrix rows are 8 consecutive x-rows, 8 halves each)
    const int lrow = 8 * ((lane >> 3) & 1) + (lane & 7);
    const int lcol = 8 * (lane >> 4);
    const unsigned int ab = smem_u32(&xs[0][16 * rh + lrow][lcol]);

    float acc[2][4], gacc[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[nt][i] = 0.f; gacc[nt][i] = 0.f; }

    // ---- prologue: fill chunks 0 and 1 (x and weights, one group each)
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (stager) cp_async16(da + s * SBYTES, pa + (std::size_t)s * KBUF);
        cp_async16(wdst + s * WSB, wsrc + (std::size_t)s * wstride);
        cp_commit();
    }

    int buf = 0;              // x stage in use
    int wbi = STAGES - 1;     // x/weight stage being filled
#pragma unroll 1
    for (int gg = 0; gg < nch; ++gg) {
        cp_wait<STAGES - 2>();   // chunk gg has landed (both x and weights)
        __syncthreads();         // stage of chunk gg-1 is now free for reuse
        const int gn = gg + STAGES - 1;
        if (gn < nch) {
            if (stager) cp_async16(da + wbi * SBYTES, pa + (std::size_t)gn * KBUF);
            cp_async16(wdst + wbi * WSB, wsrc + (std::size_t)gn * wstride);
        }
        cp_commit();

        const unsigned int abo = ab + (unsigned int)(buf * SBYTES);
        const unsigned char* ws = wsm + buf * WSB + (2 * cg) * TB + gr * 8;

        // fp32 scale for this 128-k group (half2 covers columns 2m, 2m+1)
        float sx[2], sy[2];
        {
            const std::size_t so = (std::size_t)gg * ns + csb + 2 * m;
            const float2 f0 = __half22float2(__ldg(reinterpret_cast<const __half2*>(packed_s + so)));
            const float2 f1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(packed_s + so + 8)));
            sx[0] = f0.x; sy[0] = f0.y; sx[1] = f1.x; sy[1] = f1.y;
        }

        // 8 k16 steps: 8 distinct 8 B shared values per warp = 16 banks, 4-lane broadcast
        uint2 q0 = *reinterpret_cast<const uint2*>(ws);
        uint2 q1 = *reinterpret_cast<const uint2*>(ws + TB);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            uint2 n0 = q0, n1 = q1;
            if (t < 7) {
                n0 = *reinterpret_cast<const uint2*>(ws + (t + 1) * 64);
                n1 = *reinterpret_cast<const uint2*>(ws + TB + (t + 1) * 64);
            }
            kstep(gacc, q0, q1, abo + 32 * t, m);
            q0 = n0; q1 = n1;
        }

        // fold the 128-k group with its fp32 scale
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            acc[nt][0] = fmaf(sx[nt], gacc[nt][0], acc[nt][0]);
            acc[nt][1] = fmaf(sy[nt], gacc[nt][1], acc[nt][1]);
            acc[nt][2] = fmaf(sx[nt], gacc[nt][2], acc[nt][2]);
            acc[nt][3] = fmaf(sy[nt], gacc[nt][3], acc[nt][3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) gacc[nt][i] = 0.f;
        }

        buf = (buf + 1 == STAGES) ? 0 : buf + 1;
        wbi = (wbi + 1 == STAGES) ? 0 : wbi + 1;
    }

    // ---- epilogue: c0/c1 -> row gr, c2/c3 -> row gr+8, columns 2m, 2m+1
    if (okW) {
        const std::size_t r_lo = (std::size_t)(row0 + gr) * ns;
        const std::size_t r_hi = (std::size_t)(row0 + gr + 8) * ns;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const std::size_t cc = (std::size_t)(colBase + 8 * nt + 2 * m);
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
    w4g::repack_w_kernel<<<gw, 64, 0, stream>>>(qweight, packed_w, nw, ntiles);
    const dim3 gs((nch + 63) / 64, n);
    w4g::repack_s_kernel<<<gs, 64, 0, stream>>>(scales, packed_s, n, nch);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    // 3 x stages (26.1 KB static) + 3 weight stages (30 KB dynamic) = 56.8 KB: opt in once.
    static bool attr_done = false;
    if (!attr_done) {
        cudaFuncSetAttribute(reinterpret_cast<const void*>(w4g::w4a16_gemm_kernel),
                             cudaFuncAttributeMaxDynamicSharedMemorySize, (int)w4g::WSMEM);
        attr_done = true;
    }
    const dim3 grid((n + w4g::CT - 1) / w4g::CT, 64 / w4g::BM);
    w4g::w4a16_gemm_kernel<<<grid, w4g::NTHREAD, w4g::WSMEM, stream>>>(x, packed_w, packed_s, y, n, k);
    (void)m;
}
