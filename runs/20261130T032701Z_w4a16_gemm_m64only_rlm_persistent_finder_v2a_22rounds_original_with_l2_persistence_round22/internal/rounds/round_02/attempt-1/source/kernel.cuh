
// W4A16 GEMM for m=64, n=11008, k=4096 (FP16 x, int4 weights, one FP16 scale per 128 k).
// Only this file is editable.
//
// Round 2: fp32 FFMA inner loop -> tensor cores (mma.m16n8k16).
//   * prepare_w4a16_weights now packs weight words so that a single
//     lop3.b32(0xEA) + sub.f16x2 yields the consecutive-k pair the mma B fragment wants:
//     packed_w[(g16*n + c)*2 + p], nibble of local t at bits 4*(t/2) (t even) or 16+4*(t/2) (t odd).
//   * main kernel: 138 blocks x 320 threads (10 warps), block = 32 rows x 160 columns,
//     warp = 32 rows x 16 columns = 2 m-tiles x 2 n-tiles, 4 mma per k-step of 16.
//   * x staged into shared with a 3-stage cp.async pipeline (one 128-k chunk == one scale group).
//   * fp32 per-128-k scale fold keeps the fp16 scale exact.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k

namespace w4g {

constexpr int K_DIM   = 4096;
constexpr int NW      = K_DIM / 8;          // 512 source nibble-words per column
constexpr int NG      = K_DIM / W4_GROUP;   // 32 scale groups / k-chunks
constexpr int BM      = 32;                 // rows per block
constexpr int CT      = 160;                // columns per block (10 warps x 16)
constexpr int NTHREAD = 320;                // 10 warps
constexpr int STAGES  = 3;                  // cp.async pipeline depth for x
constexpr int XS      = 136;                // padded shared row stride (halves)
constexpr int KBUF    = 128;                // k per pipeline stage
constexpr int SBYTES  = BM * XS * 2;        // 8704 bytes per stage

// ---------------------------------------------------------------- repack (untimed)

// one thread per (g16, c); threadIdx.x walks c so the 8 B store is coalesced.
__global__ void repack_w_kernel(const unsigned int* __restrict__ qweight, unsigned int* __restrict__ packed_w, int n) {
    const int g16 = blockIdx.y;
    const int c   = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= n) return;
    const unsigned int* src = qweight + (std::size_t)c * NW + 2 * g16;
    const unsigned int w0 = __ldg(src);      // k = 16*g16 + 0..7
    const unsigned int w1 = __ldg(src + 1);  // k = 16*g16 + 8..15
    unsigned int o0 = 0u, o1 = 0u;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        const unsigned int sh = (t & 1) ? (16u + 4u * (unsigned int)(t >> 1)) : (4u * (unsigned int)(t >> 1));
        o0 |= ((w0 >> (4 * t)) & 15u) << sh;
        o1 |= ((w1 >> (4 * t)) & 15u) << sh;
    }
    reinterpret_cast<uint2*>(packed_w)[(std::size_t)g16 * n + c] = make_uint2(o0, o1);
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

// ---------------------------------------------------------------- main kernel

__global__ __launch_bounds__(NTHREAD) void w4a16_gemm_kernel(const __half* __restrict__ x,
                                                            const unsigned int* __restrict__ packed_w,
                                                            const __half* __restrict__ packed_s,
                                                            __half* __restrict__ y, int n, int k) {
    __shared__ __align__(16) __half xs[STAGES][BM][XS];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gr   = lane >> 2;   // 0..7  : mma row / B-fragment column
    const int m    = lane & 3;    // 0..3  : mma k-pair index

    const int row0    = blockIdx.y * BM;
    const int colBase = blockIdx.x * CT + 16 * warp;
    const std::size_t ns = (std::size_t)n;
    const bool okW = (colBase < n);

    // ---- x staging: threads 0..255 copy 2 x 16 B (rows r0 and r0+16 of the block)
    const int  i0     = tid & 255;
    const bool stager = (tid < 256);
    const int  r0     = i0 >> 4;
    const int  j0     = (i0 & 15) * 8;
    const __half* pa = x + (std::size_t)(row0 + r0) * k + j0;
    const __half* pb = pa + 16 * (std::size_t)k;
    const unsigned int da = smem_u32(&xs[0][r0][j0]);
    const unsigned int db = smem_u32(&xs[0][r0 + 16][j0]);

    // ---- ldmatrix addresses (matrix rows are 8 consecutive x-rows, 8 halves each)
    const int lrow = 8 * ((lane >> 3) & 1) + (lane & 7);
    const int lcol = 8 * (lane >> 4);
    const unsigned int ab0 = smem_u32(&xs[0][lrow][lcol]);
    const unsigned int ab1 = smem_u32(&xs[0][lrow + 16][lcol]);

    // ---- weights: column (colBase + 8*nt + gr), two words per k-step
    const std::size_t wstep = (std::size_t)n * 2;                  // words per g16 step
    const std::size_t wbase = ((std::size_t)colBase + gr) * 2;     // + gg*8*wstep + t*wstep + 16*nt

    float acc[2][2][4], gacc[2][2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) { acc[mt][nt][i] = 0.f; gacc[mt][nt][i] = 0.f; }

    // ---- prologue: fill STAGES-1 chunks
    int wb = STAGES - 1;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (stager) {
            cp_async16(da + s * SBYTES, pa + s * KBUF);
            cp_async16(db + s * SBYTES, pb + s * KBUF);
        }
        cp_commit();
    }

    int buf = 0;
#pragma unroll 1
    for (int gg = 0; gg < NG; ++gg) {
        cp_wait<STAGES - 2>();   // chunk gg has landed
        __syncthreads();         // visible to all warps; buffer of chunk gg-1 is now free
        if (gg + STAGES - 1 < NG && stager) {
            const int koff = (gg + STAGES - 1) * KBUF;
            cp_async16(da + wb * SBYTES, pa + koff);
            cp_async16(db + wb * SBYTES, pb + koff);
        }
        cp_commit();

        const unsigned int bo = buf * SBYTES;
        float sx[2], sy[2];
        if (okW) {
            const std::size_t so = (std::size_t)gg * ns + colBase + 2 * m;
            const float2 f0 = __half22float2(__ldg(reinterpret_cast<const __half2*>(packed_s + so)));
            const float2 f1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(packed_s + so + 8)));
            sx[0] = f0.x; sy[0] = f0.y; sx[1] = f1.x; sy[1] = f1.y;
        } else {
            sx[0] = 0.f; sy[0] = 0.f; sx[1] = 0.f; sy[1] = 0.f;
        }

        const unsigned int* __restrict__ wp = packed_w + wbase + (std::size_t)gg * 8 * wstep;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            unsigned int b[2][2];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint2 q = okW ? __ldg(reinterpret_cast<const uint2*>(wp + (std::size_t)t * wstep + 16 * nt))
                                    : make_uint2(0u, 0u);
                b[nt][0] = deq_pair(q.x >> (4 * m));
                b[nt][1] = deq_pair(q.y >> (4 * m));
            }
            unsigned int a[2][4];
            ldm_x4(a[0], ab0 + bo + 32 * t);
            ldm_x4(a[1], ab1 + bo + 32 * t);
            mma16816(gacc[0][0], a[0], b[0]);
            mma16816(gacc[0][1], a[0], b[1]);
            mma16816(gacc[1][0], a[1], b[0]);
            mma16816(gacc[1][1], a[1], b[1]);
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

        buf = (buf + 1 == STAGES) ? 0 : buf + 1;
        wb  = (wb  + 1 == STAGES) ? 0 : wb  + 1;
    }

    // ---- epilogue: c0/c1 -> row gr, c2/c3 -> row gr+8, columns 2m, 2m+1
    if (okW) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const std::size_t r_lo = (std::size_t)(row0 + 16 * mt + gr) * ns;
            const std::size_t r_hi = (std::size_t)(row0 + 16 * mt + gr + 8) * ns;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const std::size_t cc = (std::size_t)(colBase + 8 * nt + 2 * m);
                *reinterpret_cast<__half2*>(y + r_lo + cc) =
                    __floats2half2_rn(acc[mt][nt][0], acc[mt][nt][1]);
                *reinterpret_cast<__half2*>(y + r_hi + cc) =
                    __floats2half2_rn(acc[mt][nt][2], acc[mt][nt][3]);
            }
        }
    }
}

}  // namespace w4g

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int g16 = k / 16;
    const int ng  = k / W4_GROUP;
    const dim3 gw((n + 127) / 128, g16);
    w4g::repack_w_kernel<<<gw, 128, 0, stream>>>(qweight, packed_w, n);
    const dim3 gs((ng + 63) / 64, n);
    w4g::repack_s_kernel<<<gs, 64, 0, stream>>>(scales, packed_s, n, ng);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + w4g::CT - 1) / w4g::CT, 64 / w4g::BM);
    w4g::w4a16_gemm_kernel<<<grid, w4g::NTHREAD, 0, stream>>>(x, packed_w, packed_s, y, n, k);
    (void)m;
}
