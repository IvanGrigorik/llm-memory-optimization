
// W4A16 GEMM specialised for m=64, n=11008, k=4096 (group 128). Only this file is editable.
//
// Warps are the scarce resource: with one warp per 8 columns the grid can only hold n/8 = 1376 warps
// (9.7 per SM) and the profile showed the kernel latency bound there. So the M=64 tile is split over
// warp pairs INSIDE the block: 20 warps, warp (g, h) owning columns [8g, 8g+8) and rows [32h, 32h+32)
// of the same block, i.e. 19.4 warps/SM. Because both halves of a pair read the same staged x tile
// and the same staged weight group, this doubles the warp count without duplicating any memory
// traffic or instruction count - unlike splitting m across blocks. Per warp the inner loop halves to
// 2 ldmatrix + 2 mma per k-tile, which shortens the dependency chain that stalled the 10-warp version.
// Weights stream once from DRAM through a 4-stage cp.async pipeline; x is staged in shared with a +8
// padding that keeps the ldmatrix reads bank-conflict free. The int4 -> fp16 dequant is exact
// (nibble-8 via PRMT+LOP3+magic constant) and the per-128 scale is folded into FP32 accumulators,
// with the first mma of each group writing a zero C operand so no accumulator clearing is needed.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

constexpr int W4_GROUP = 128;

namespace w4 {

constexpr int kMTile   = 64;                        // rows per block (m == 64)
constexpr int kNTile   = 80;                        // columns per block
constexpr int kKTile   = 128;                       // k per pipeline stage
constexpr int kStages  = 4;                         // cp.async stages
constexpr int kWarps   = 20;                        // 10 column groups x 2 row halves
constexpr int kThreads = kWarps * 32;
constexpr int kNWarp   = 8;                         // columns per warp
constexpr int kMTiles  = 2;                         // m16 tiles per warp (32 rows)
constexpr int kALD     = kKTile + 8;                // padded row stride in halves (conflict free)
constexpr int kGroups  = kNTile / 8;                // 8-column groups per block
constexpr int kKTiles  = kKTile / 16;               // 16-wide k tiles per stage
constexpr int kBStage  = kGroups * kKTiles * 64;    // packed weight bytes per stage
constexpr int kAStage  = kMTile * kALD * 2;         // x bytes per stage
constexpr int kColsPer = kKTile / 8;                // 16 B chunks per x row in a stage
constexpr int kAChunks = kMTile * kColsPer;         // 16 B cp.async chunks per A stage
constexpr int kBChunks = kGroups * kKTiles * 4;     // 16 B cp.async chunks per B stage
constexpr int kAIter   = (kAChunks + kThreads - 1) / kThreads;

__device__ __forceinline__ unsigned cvta_shared(const void* p) {
    return (unsigned)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(unsigned s, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(g));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldm_x4(unsigned a, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void mma16816(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1,
                                         unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816_rz(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1,
                                            unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{0f00000000,0f00000000,0f00000000,0f00000000};\n"
        : "=f"(c0), "=f"(c1), "=f"(c2), "=f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ __half2 u2h(unsigned u) { __half2 h; memcpy(&h, &u, 4); return h; }
__device__ __forceinline__ unsigned h2u(__half2 h) { unsigned u; memcpy(&u, &h, 4); return u; }
// (a & 0x000f000f) | 0x64006400 in one LOP3: int4 nibbles -> fp16 with exponent 0x6400
__device__ __forceinline__ unsigned lop3_nib(unsigned a) {
    unsigned r;
    asm("lop3.b32 %0, %1, 0x000f000f, 0x64006400, 0xEA;\n" : "=r"(r) : "r"(a));
    return r;
}
__device__ __forceinline__ unsigned prmt(unsigned a, unsigned b, unsigned sel) {
    unsigned r;
    asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

// Repack int4 weights into fragment order [(k/16)][n/8][64B]; inside a 64B block byte 2*j holds the
// nibble pair of word (2*t16) byte j and byte 2*j+1 the pair of word (2*t16+1).
__global__ void repack_w4a16_kernel(const unsigned int* __restrict__ qweight, unsigned int* __restrict__ packed_w,
                                    int n, int k) {
    const int nt16 = k >> 4;
    const int ng = n >> 3;
    const long total = (long)ng * nt16 * 32;
    const long stride = (long)gridDim.x * blockDim.x;
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int lane = (int)(idx & 31);
        long rest = idx >> 5;
        int g = (int)(rest % ng);
        int t16 = (int)(rest / ng);
        int c = (g << 3) + (lane >> 2);
        int j = lane & 3;
        const unsigned int* w = qweight + (size_t)c * (k >> 3);
        unsigned int w0 = w[2 * t16], w1 = w[2 * t16 + 1];
        unsigned char* out = reinterpret_cast<unsigned char*>(packed_w) + (idx << 1);
        out[0] = (unsigned char)((w0 >> (8 * j)) & 0xFFu);
        out[1] = (unsigned char)((w1 >> (8 * j)) & 0xFFu);
    }
}

}  // namespace w4

__global__ void __launch_bounds__(w4::kThreads, 1)
w4a16_gemm_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ packed_w,
                  const __half* __restrict__ packed_s, __half* __restrict__ y, int m, int n, int k) {
    using namespace w4;
    extern __shared__ char smem[];
    __half* As = reinterpret_cast<__half*>(smem);
    char* Bs = reinterpret_cast<char*>(As + (size_t)kStages * (kMTile * kALD));
    __half* Ss = reinterpret_cast<__half*>(Bs + (size_t)kStages * kBStage);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = warp >> 1;          // column group of this warp
    const int mrow0 = (warp & 1) * 32; // row half of this warp
    const int ngrp = (k + 127) >> 7;
    const int cbase = blockIdx.x * kNTile;

    if ((ngrp & (ngrp - 1)) == 0) {           // k/128 is a power of two: shift instead of divide
        const int lg = 31 - __clz(ngrp);
        for (int i = tid; i < kNTile * ngrp; i += kThreads) {
            int gc = cbase + (i >> lg);
            if (gc >= n) gc = n - 1;
            Ss[i] = packed_s[(size_t)gc * ngrp + (i & (ngrp - 1))];
        }
    } else {
        for (int i = tid; i < kNTile * ngrp; i += kThreads) {
            int col = i / ngrp, gr = i - col * ngrp;
            int gc = cbase + col;
            if (gc >= n) gc = n - 1;
            Ss[i] = packed_s[(size_t)gc * ngrp + gr];
        }
    }

    // ---- hoisted x load descriptors: kAIter 16 B chunks per thread ----
    unsigned aS[kAIter];
    const __half* aG[kAIter];
    bool aDo[kAIter];
#pragma unroll
    for (int u = 0; u < kAIter; ++u) {
        int c = tid + kThreads * u;
        aDo[u] = c < kAChunks;
        int row = c / kColsPer, kc = c & (kColsPer - 1);
        if (row >= kMTile) row = kMTile - 1;
        int gr = row < m ? row : m - 1;
        aS[u] = cvta_shared(As + row * kALD + kc * 8);
        aG[u] = x + (size_t)gr * k + kc * 8;
    }
    // ---- hoisted weight descriptor: one 16 B chunk per thread (kBChunks = 160 of 640) ----
    const int ng8 = n >> 3;
    unsigned bS = 0;
    const char* bG = reinterpret_cast<const char*>(packed_w);
    const bool bDo = tid < kBChunks;
    if (bDo) {
        int gg = cbase / 8 + (tid >> 5), r = tid & 31;   // 32 chunks per group (8 k-tiles x 4)
        int kt = r >> 2, sc = r & 3;
        if (gg >= ng8) gg = ng8 - 1;
        bS = cvta_shared(Bs + (tid >> 5) * kKTiles * 64 + kt * 64 + sc * 16);
        bG = reinterpret_cast<const char*>(packed_w) + ((size_t)kt * ng8 + gg) * 64 + sc * 16;
    }
    const long bStep = (long)ng8 * 64 * kKTiles;   // weight bytes per stage

    float acc[kMTiles][4];    // fp32 total
    float accg[kMTiles][4];   // per-128-group partial
#pragma unroll
    for (int a = 0; a < kMTiles; ++a)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[a][c] = 0.f;

    const int nstages = (k + kKTile - 1) / kKTile;
    for (int s = 0; s < kStages - 1; ++s) {
#pragma unroll
        for (int u = 0; u < kAIter; ++u)
            if (aDo[u]) cp_async16(aS[u] + s * kAStage, aG[u] + s * kKTile);
        if (bDo) cp_async16(bS + s * kBStage, bG + (size_t)s * bStep);
        cp_commit();
    }

    const __half2 magic = __half2half2(__float2half(1032.0f));
    const int rbase = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int koff_hi = 8 * (lane >> 4);
    const int sc0 = (g * kNWarp + 2 * (lane & 3)) * ngrp;
    const unsigned aBase = cvta_shared(As) + (mrow0 + rbase) * kALD * 2 + koff_hi * 2;
    const unsigned aMStep = 16 * kALD * 2;      // bytes between m16 tiles
    int bf = 0;

    for (int st = 0; st < nstages; ++st) {
        cp_wait<kStages - 2>();
        __syncthreads();
        const unsigned p0 = aBase + bf * kAStage;
        const uint16_t* Bb = reinterpret_cast<const uint16_t*>(Bs + bf * kBStage) + g * kKTiles * 32 + lane;
        unsigned pw[kKTiles];
#pragma unroll
        for (int ks = 0; ks < kKTiles; ++ks) pw[ks] = (unsigned)Bb[ks * 32];

#pragma unroll
        for (int ks = 0; ks < kKTiles; ++ks) {
            unsigned afr[kMTiles][4];
            const unsigned aks = p0 + ks * 32;
#pragma unroll
            for (int mi = 0; mi < kMTiles; ++mi)
                ldm_x4(aks + mi * aMStep, afr[mi][0], afr[mi][1], afr[mi][2], afr[mi][3]);
            unsigned p = pw[ks];
            unsigned q = p >> 4;
            unsigned b0 = h2u(__hsub2(u2h(lop3_nib(prmt(p, q, 0x0400))), magic));  // (nibble k, k+8)
            unsigned b1 = h2u(__hsub2(u2h(lop3_nib(prmt(p, q, 0x0501))), magic));  // (nibble k+1, k+9)
            if (ks == 0) {
#pragma unroll
                for (int mi = 0; mi < kMTiles; ++mi)
                    mma16816_rz(accg[mi][0], accg[mi][1], accg[mi][2], accg[mi][3], afr[mi][0], afr[mi][1],
                                afr[mi][2], afr[mi][3], b0, b1);
            } else {
#pragma unroll
                for (int mi = 0; mi < kMTiles; ++mi)
                    mma16816(accg[mi][0], accg[mi][1], accg[mi][2], accg[mi][3], afr[mi][0], afr[mi][1], afr[mi][2],
                             afr[mi][3], b0, b1);
            }
        }
        // fold the exact group scale into the fp32 total (one scale group per stage)
        {
            const int grp = st < ngrp ? st : ngrp - 1;
            float s0 = __half2float(Ss[sc0 + grp]);
            float s1 = __half2float(Ss[sc0 + ngrp + grp]);
#pragma unroll
            for (int mi = 0; mi < kMTiles; ++mi) {
                acc[mi][0] += accg[mi][0] * s0;
                acc[mi][1] += accg[mi][1] * s1;
                acc[mi][2] += accg[mi][2] * s0;
                acc[mi][3] += accg[mi][3] * s1;
            }
        }
        const int nxt = st + kStages - 1;
        if (nxt < nstages) {
            int lb = bf + kStages - 1;
            if (lb >= kStages) lb -= kStages;
#pragma unroll
            for (int u = 0; u < kAIter; ++u)
                if (aDo[u]) cp_async16(aS[u] + lb * kAStage, aG[u] + nxt * kKTile);
            if (bDo) cp_async16(bS + lb * kBStage, bG + (size_t)nxt * bStep);
        }
        cp_commit();
        bf = (bf + 1 == kStages) ? 0 : bf + 1;
    }

    const int r0 = lane >> 2;
    const int coff = 2 * (lane & 3);
#pragma unroll
    for (int mi = 0; mi < kMTiles; ++mi) {
        int cc = cbase + g * kNWarp + coff;
        if (cc < n) {
            int ra = mrow0 + mi * 16 + r0;
            int rb = ra + 8;
            if (ra < m) {
                y[(size_t)ra * n + cc] = __float2half_rn(acc[mi][0]);
                y[(size_t)ra * n + cc + 1] = __float2half_rn(acc[mi][1]);
            }
            if (rb < m) {
                y[(size_t)rb * n + cc] = __float2half_rn(acc[mi][2]);
                y[(size_t)rb * n + cc + 1] = __float2half_rn(acc[mi][3]);
            }
        }
    }
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const long total = (long)(n >> 3) * (k >> 4) * 32;
    int threads = 256;
    long blocks = (total + threads - 1) / threads;
    if (blocks > 4096) blocks = 4096;
    if (blocks < 1) blocks = 1;
    w4::repack_w4a16_kernel<<<(int)blocks, threads, 0, stream>>>(qweight, packed_w, n, k);
    cudaMemcpyAsync(packed_s, scales, static_cast<std::size_t>(n) * (k / W4_GROUP) * sizeof(__half),
                    cudaMemcpyDeviceToDevice, stream);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const int ngrp = (k + 127) >> 7;
    const size_t shmem = (size_t)w4::kStages * w4::kAStage + (size_t)w4::kStages * w4::kBStage +
                         (size_t)w4::kNTile * ngrp * 2;
    static bool init = false;
    if (!init) {
        cudaFuncSetAttribute(w4a16_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem);
        init = true;
    }
    const int grid = (n + w4::kNTile - 1) / w4::kNTile;
    w4a16_gemm_kernel<<<grid, w4::kThreads, shmem, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
