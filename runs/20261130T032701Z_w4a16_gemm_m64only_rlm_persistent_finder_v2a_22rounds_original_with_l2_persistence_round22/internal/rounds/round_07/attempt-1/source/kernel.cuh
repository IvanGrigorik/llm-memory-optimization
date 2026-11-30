
// W4A16 GEMM for m=64, n=11008, k=4096 (FP16 x, int4 weights, one FP16 scale per 128 k).
// Only this file is editable.
//
// Round 7 (built on round 5): round 4's launch geometry with round 5's per-warp cost.
//   * 640 threads / 20 warps, block 32 rows x 160 cols, one block per SM (20 warps/SM).
//   * each warp owns 32 rows x 8 columns = 2 m-tiles x 1 n-tile -> 2 mma per k16 step,
//     one uint4 (16 B) shared weight read per k-step pair, 1 dequant per mma.
//   * weight staging is exactly one 16 B cp.async per thread: tile blockIdx.x*20 + warp.
//   * 4 stages for x and weights, cp_wait<2>, one commit group per 128-k chunk.
// packed_w / packed_s layouts and the repack kernels are round 5's, unchanged.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k

namespace w4g {

constexpr int BM      = 32;                 // rows per block
constexpr int CT      = 160;                // columns per block (20 warps x 8)
constexpr int NTHREAD = 640;                // 20 warps
constexpr int STAGES  = 4;                  // cp.async depth (x and weights), 3 in flight
constexpr int XS      = 136;                // padded shared row stride (halves)
constexpr int KBUF    = 128;                // k per pipeline stage
constexpr int SBYTES  = BM * XS * 2;        // 8704 bytes per x stage
constexpr int TC      = 8;                  // columns per weight tile (= columns per warp)
constexpr int TB      = 512;                // bytes of one chunk of one weight tile
constexpr int NTB     = CT / TC;            // 20 weight tiles per block
constexpr int WSB     = NTB * TB;           // 10240 bytes per weight stage
constexpr int WSMEM   = STAGES * WSB;       // 40960 bytes of dynamic shared memory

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

// one k16 step: two A fragments (m-tiles 16 rows apart) and one B fragment (this warp's 8 columns)
__device__ __forceinline__ void kstep1(float (&gacc)[2][4], unsigned int (&a0)[4], unsigned int (&a1)[4],
                                       unsigned int w0, unsigned int w1, unsigned int a0addr, unsigned int a1addr,
                                       int m) {
    unsigned int b[2];
    ldm_x4(a0, a0addr);
    ldm_x4(a1, a1addr);
    b[0] = deq_pair(w0 >> (4 * m));
    b[1] = deq_pair(w1 >> (4 * m));
    mma16816(gacc[0], a0, b);
    mma16816(gacc[1], a1, b);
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
    const int warp = tid >> 5;    // 0..19 : also this warp's 8-column tile index in the block
    const int gr   = lane >> 2;   // 0..7  : mma row / B-fragment column
    const int m    = lane & 3;    // 0..3  : mma k-pair index

    const int rowB    = blockIdx.y * BM;
    const int colBase = blockIdx.x * CT + TC * warp;
    const std::size_t ns = (std::size_t)n;
    const bool okW = (colBase + TC <= n);
    const int  csb = okW ? colBase : 0;              // safe column base for predicated warps

    const int ntiles = n / 8;
    const int nch    = k / 128;

    // ---- x staging: threads 0..511 copy one 16 B chunk each (32 rows x 128 halves per stage)
    const bool stager = (tid < 512);
    const int  r0 = (tid >> 4) & 31;   // row 0..31
    const int  j0 = (tid & 15) * 8;    // 0..120
    const __half* px = x + (std::size_t)(rowB + r0) * k + j0;
    const unsigned int dx = smem_u32(&xs[0][r0][j0]);

    // ---- weight staging: exactly one 16 B copy per thread, warp -> its own tile slot
    const int wtile = min((int)blockIdx.x * NTB + warp, ntiles - 1);   // clamp for the last block
    const std::size_t wstride = (std::size_t)ntiles * TB;              // one 128-k group
    const char* pw = reinterpret_cast<const char*>(packed_w) + (std::size_t)wtile * TB + lane * 16;
    const unsigned int dw = smem_u32(wsm + warp * TB + lane * 16);

    // ---- ldmatrix addresses (matrix rows are 8 consecutive x-rows, 8 halves each)
    const int lrow = 8 * ((lane >> 3) & 1) + (lane & 7);
    const int lcol = 8 * (lane >> 4);
    const unsigned int ab0 = smem_u32(&xs[0][lrow][lcol]);   // m-tile 0 (block rows 0..15)
    const unsigned int ab1 = ab0 + 16 * XS * 2;              // m-tile 1 (block rows 16..31)

    float acc[2][4], gacc[2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[mt][i] = 0.f; gacc[mt][i] = 0.f; }

    auto issue = [&](int g, int st) {   // one chunk: x (16 B, 512 threads) + weights (16 B, all threads)
        if (stager) cp_async16(dx + st * SBYTES, px + (std::size_t)g * KBUF);
        cp_async16(dw + st * WSB, pw + (std::size_t)g * wstride);
    };

    // ---- prologue: 3 chunks in flight, one commit group per chunk
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nch) issue(s, s);
        cp_commit();
    }

#pragma unroll 1
    for (int gg = 0; gg < nch; ++gg) {
        cp_wait<STAGES - 2>();   // chunk gg has landed (both x and weights)
        __syncthreads();         // stage of chunk gg-1 is now free for reuse
        const int gn = gg + STAGES - 1;
        if (gn < nch) issue(gn, gn & (STAGES - 1));
        cp_commit();

        const int buf = gg & (STAGES - 1);
        const unsigned int b0 = ab0 + (unsigned int)(buf * SBYTES);
        const unsigned int b1 = ab1 + (unsigned int)(buf * SBYTES);
        const unsigned char* ws = wsm + buf * WSB + warp * TB + gr * 16;

        // fp32 scale for this 128-k group (half2 covers columns 2m, 2m+1)
        float sx, sy;
        {
            const std::size_t so = (std::size_t)gg * ns + csb + 2 * m;
            const float2 f = __half22float2(__ldg(reinterpret_cast<const __half2*>(packed_s + so)));
            sx = f.x; sy = f.y;
        }

        unsigned int a0[4], a1[4];
        // 4 x 16 B shared reads per warp-chunk: 8 distinct values, 4-lane broadcast, 1 wavefront
#pragma unroll
        for (int t2 = 0; t2 < 4; ++t2) {
            const uint4 q = *reinterpret_cast<const uint4*>(ws + t2 * 128);
            kstep1(gacc, a0, a1, q.x, q.y, b0 + 64 * t2, b1 + 64 * t2, m);        // k16 step 2*t2
            kstep1(gacc, a0, a1, q.z, q.w, b0 + 64 * t2 + 32, b1 + 64 * t2 + 32, m);  // step 2*t2+1
        }

        // fold the 128-k group with its fp32 scale
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            acc[mt][0] = fmaf(sx, gacc[mt][0], acc[mt][0]);
            acc[mt][1] = fmaf(sy, gacc[mt][1], acc[mt][1]);
            acc[mt][2] = fmaf(sx, gacc[mt][2], acc[mt][2]);
            acc[mt][3] = fmaf(sy, gacc[mt][3], acc[mt][3]);
#pragma unroll
            for (int i = 0; i < 4; ++i) gacc[mt][i] = 0.f;
        }
    }

    // ---- epilogue: c0/c1 -> row gr, c2/c3 -> row gr+8, columns colBase + 2m, +2m+1
    if (okW) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const std::size_t r_lo = (std::size_t)(rowB + 16 * mt + gr) * ns;
            const std::size_t r_hi = r_lo + 8 * ns;
            const std::size_t cc = (std::size_t)(colBase + 2 * m);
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
    // 4 x stages (34.8 KB static) + 4 weight stages (40 KB dynamic) = 74.8 KB: opt in once.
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
