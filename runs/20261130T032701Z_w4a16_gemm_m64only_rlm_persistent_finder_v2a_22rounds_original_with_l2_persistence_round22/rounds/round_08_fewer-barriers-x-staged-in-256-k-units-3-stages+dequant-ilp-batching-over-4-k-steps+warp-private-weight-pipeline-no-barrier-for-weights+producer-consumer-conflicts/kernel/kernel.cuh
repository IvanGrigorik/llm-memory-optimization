// W4A16 GEMM for m=64, n=11008, k=4096 (FP16 x, int4 weights, one FP16 scale per 128 k).
// Only this file is editable.
//
// Round 8 (from round 5): same tile/geometry, latency-hiding changes.
//   * x is staged in 256-k units: xs[3 stages][32 rows][264 halves], so one barrier covers
//     two 128-k chunks -> 16 __syncthreads instead of 32.  xs lives in dynamic shared memory
//     (50,688 B of static shared would break the 48 KB static cap).
//   * weights are warp-private (each warp stages only its own two 8-column tiles) -> no
//     barrier is needed for them, only the per-thread cp.async wait (+ __syncwarp on the
//     odd iterations, where there is no block barrier).
//   * the dequant chain is batched over 4 k16 steps (4 uint4 LDS, 16 deq_pair) before the
//     8 ldmatrix / 16 mma, so the SHF->LOP3->HADD2 latency is covered inside the warp.
//   * pipeline: 1 commit group per 128-k chunk, cp_wait<1> (group gg-1 still in flight,
//     group gg-2 guaranteed complete: exactly what the x unit copied at gg-2 and the weight
//     chunk copied at gg-3 need).  packed_w / packed_s layouts are bit-identical to round 5.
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
    __half* __restrict__ xs        = reinterpret_cast<__half*>(smem);   // XBYTES of staged x
    unsigned char* __restrict__ wsm = smem + XBYTES;                    // WSMEM of staged weights

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gr   = lane >> 2;   // 0..7  : mma row / B-fragment column
    const int m    = lane & 3;    // 0..3  : mma k-pair index
    const int cg   = warp;        // 0..9  : this warp's 16 columns

    const int rowB    = blockIdx.y * BM;
    const int colBase = blockIdx.x * CT + 16 * cg;
    const std::size_t ns = (std::size_t)n;
    const bool okW = (colBase + 16 <= n);
    const int  csb = okW ? colBase : 0;              // safe column base for predicated warps

    const int ntiles = n / 8;
    const int nch    = k / 128;

    // ---- x staging: 4 x 16 B per thread per 256-k unit (1024 chunks of 8 halves)
    const __half* xbase = x + (std::size_t)rowB * k;
    const unsigned int xsb = smem_u32(xs);

    // ---- weight staging: this warp owns tiles 20*bx + 2w and +2w+1, 2 x 16 B per lane
    const int wslot = 2 * warp + (lane >> 4);            // 0..19 : tile inside the block
    const int woff  = (lane & 15) * 16;                  // 0..240 (+256 for the upper half)
    const int wti   = min((int)blockIdx.x * NTB + wslot, ntiles - 1);   // clamp for the last block
    const std::size_t wstride = (std::size_t)ntiles * TB;               // one 128-k group
    const char* pw = reinterpret_cast<const char*>(packed_w) + (std::size_t)wti * TB + woff;
    const unsigned int dw = smem_u32(wsm) + (unsigned int)(wslot * TB + woff);

    // ---- ldmatrix addresses (matrix rows are 8 consecutive x-rows, 8 halves each)
    const int lrow = 8 * ((lane >> 3) & 1) + (lane & 7);
    const int lcol = 8 * (lane >> 4);
    const unsigned int ab = smem_u32(xs + lrow * XS + lcol);   // m-tile 0; m-tile 1 is +16 rows

    float acc[2][2][4], gacc[2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) { acc[mt][nt][i] = 0.f; gacc[mt][nt][i] = 0.f; }

    // one 256-k unit of x (chunks `unit` and `unit+1`) into stage stg
    auto issue_x = [&](int unit, int stg) {
        const int koff = unit * 128;
        const unsigned int db = xsb + (unsigned int)(stg * XSB);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int i = tid + q * NTHREAD;
            if (i < 1024) {
                const int r = i >> 5;
                const int j = (i & 31) * 8;
                cp_async16(db + (unsigned int)((r * XS + j) * 2),
                           xbase + (std::size_t)r * k + (koff + j));
            }
        }
    };
    // chunk g of this warp's two weight tiles into stage stg (warp-private bytes)
    auto issue_w = [&](int g, int stg) {
        const char* s = pw + (std::size_t)g * wstride;
        const unsigned int d = dw + (unsigned int)(stg * WSB);
        cp_async16(d, s);
        cp_async16(d + 256, s + 256);
    };

    // ---- prologue: 3 commit groups (weights 0..2 + x unit 0); chunk gg is read at gg
    if (nch > 0) { issue_w(0, 0); issue_x(0, 0); }
    cp_commit();
    if (nch > 1) issue_w(1, 1);
    cp_commit();
    if (nch > 2) issue_w(2, 2);
    cp_commit();

#pragma unroll 1
    for (int gg = 0; gg < nch; ++gg) {
        cp_wait<1>();            // group gg-2 done: x unit for chunk gg (copied at gg-2), weights at gg-3
        if ((gg & 1) == 0) {
            __syncthreads();     // the stage being refilled below was last read at gg-3
            if (gg + 2 < nch) issue_x(gg + 2, ((gg >> 1) + 1) % 3);
        } else {
            __syncwarp();        // warp-private weights: only the warp's own copies must land
        }
        if (gg + 3 < nch) issue_w(gg + 3, (gg + 3) & 3);
        cp_commit();

        const int buf = gg & 3;
        const unsigned int abo = ab + (unsigned int)(((gg >> 1) % 3) * XSB + (gg & 1) * 256);
        const unsigned char* ws = wsm + buf * WSB + (2 * cg) * TB + gr * 16;

        // fp32 scale for this 128-k group (half2 covers columns 2m, 2m+1)
        float sx[2], sy[2];
        {
            const std::size_t so = (std::size_t)gg * ns + csb + 2 * m;
            const float2 f0 = __half22float2(__ldg(reinterpret_cast<const __half2*>(packed_s + so)));
            const float2 f1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(packed_s + so + 8)));
            sx[0] = f0.x; sy[0] = f0.y; sx[1] = f1.x; sy[1] = f1.y;
        }

        // 4 k16 steps per batch: all 4 uint4 shared reads + 16 deq_pair first, then 8
        // ldmatrix and 16 mma, so the dequant latency is covered inside the warp.
        unsigned int a0[4], a1[4];
        unsigned int b[2][4][2];
        const int sh = 4 * m;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const uint4 q0a = *reinterpret_cast<const uint4*>(ws + (2 * t) * 128);        // k16 4t, 4t+1
            const uint4 q0b = *reinterpret_cast<const uint4*>(ws + (2 * t + 1) * 128);    // k16 4t+2, 4t+3
            const uint4 q1a = *reinterpret_cast<const uint4*>(ws + TB + (2 * t) * 128);
            const uint4 q1b = *reinterpret_cast<const uint4*>(ws + TB + (2 * t + 1) * 128);
            b[0][0][0] = deq_pair(q0a.x >> sh); b[0][0][1] = deq_pair(q0a.y >> sh);
            b[0][1][0] = deq_pair(q0a.z >> sh); b[0][1][1] = deq_pair(q0a.w >> sh);
            b[0][2][0] = deq_pair(q0b.x >> sh); b[0][2][1] = deq_pair(q0b.y >> sh);
            b[0][3][0] = deq_pair(q0b.z >> sh); b[0][3][1] = deq_pair(q0b.w >> sh);
            b[1][0][0] = deq_pair(q1a.x >> sh); b[1][0][1] = deq_pair(q1a.y >> sh);
            b[1][1][0] = deq_pair(q1a.z >> sh); b[1][1][1] = deq_pair(q1a.w >> sh);
            b[1][2][0] = deq_pair(q1b.x >> sh); b[1][2][1] = deq_pair(q1b.y >> sh);
            b[1][3][0] = deq_pair(q1b.z >> sh); b[1][3][1] = deq_pair(q1b.w >> sh);
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const unsigned int addr = abo + (unsigned int)(32 * (4 * t + ks));
                ldm_x4(a0, addr);
                ldm_x4(a1, addr + 16 * XS * 2);
                mma16816(gacc[0][0], a0, b[0][ks]);
                mma16816(gacc[0][1], a0, b[1][ks]);
                mma16816(gacc[1][0], a1, b[0][ks]);
                mma16816(gacc[1][1], a1, b[1][ks]);
            }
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
