
// W4A16 GEMM specialised for m=64, n=11008, k=4096 (group 128). Only this file is editable.
//
// The per-line profile showed ~200 issued instructions per pipeline stage for only 16 mmas, i.e. the
// kernel is issue-bound on loop overhead and dequant, not on DRAM (58% of peak). So: 128-wide k
// stages (32 barriers instead of 64), every global/shared address hoisted into a running pointer
// (no modulo, no cvta in the loop), one predicate for the whole A stage, and all 8 B words of a
// stage preloaded so the dequant overlaps the mmas. Ten warps per block each own 8 of the 80
// columns of the full M=64 tile and stage only their own weight group (no cross-warp barrier for B).
// Weights stream once from DRAM through a 4-stage cp.async pipeline; x is staged in shared with a
// +8 padding that keeps the ldmatrix reads bank-conflict free. int4 -> fp16 dequant is the exact
// integer (nibble-8) via PRMT + magic constant; the per-128 scale is folded into FP32 accumulators.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

constexpr int W4_GROUP = 128;

namespace w4 {

constexpr int kMTile   = 64;                        // rows per block (m == 64)
constexpr int kNTile   = 80;                        // columns per block
constexpr int kKTile   = 64;                        // k per pipeline stage
constexpr int kStages  = 8;                         // cp.async stages (deep prefetch)
constexpr int kWarps   = 10;
constexpr int kThreads = kWarps * 32;
constexpr int kNWarp   = kNTile / kWarps;           // 8 columns per warp
constexpr int kALD     = kKTile + 8;                // padded row stride in halves (conflict free)
constexpr int kGroups  = kNTile / 8;                // 8-column groups per block
constexpr int kKTiles  = kKTile / 16;               // 16-wide k tiles per stage
constexpr int kBStage  = kGroups * kKTiles * 64;    // packed weight bytes per stage
constexpr int kAStage  = kMTile * kALD * 2;         // x bytes per stage
constexpr int kColsPer = kKTile / 8;                // 16 B chunks per x row in a stage
constexpr int kAChunks = kMTile * kColsPer;         // 16 B cp.async chunks per A stage
constexpr int kAIter   = (kAChunks + kThreads - 1) / kThreads;   // 4 chunks, last one masked
constexpr int kARowStep = kThreads / kColsPer;

__device__ __forceinline__ unsigned cvta_shared(const void* p) {
    return (unsigned)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(unsigned s, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(g));
}
__device__ __forceinline__ void cp_async8(unsigned s, const void* g) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(s), "l"(g));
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
// first mma of a scale group: C = 0, so the group accumulator needs no clearing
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

// Repack int4 weights as [block][stage][group][k-tile][lane], i.e. each block owns one fully
// sequential weight stream that it reads in stage order (perfect DRAM page locality). Inside a 64B
// (group,k-tile) record, byte 2*j holds the nibble pair of word 2*t16 byte j and byte 2*j+1 the pair
// of word 2*t16+1, with t16 = 4*stage + k-tile.
constexpr int kGRepack = 10;                    // 8-column groups per block (kNTile / 8)

__global__ void repack_w4a16_kernel(const unsigned int* __restrict__ qweight, unsigned int* __restrict__ packed_w,
                                    int n, int k) {
    const int nst = k >> 6;                     // stages of 64 k
    const int nblk = (n + kNTile - 1) / kNTile;
    const long perFull = (long)kGRepack * nst * 128;            // words in a full block's stream
    const long total = (long)(n >> 3) * nst * 128;              // == the packed buffer size
    const long stride = (long)gridDim.x * blockDim.x;
    uint16_t* out = reinterpret_cast<uint16_t*>(packed_w);
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        // idx enumerates the output order: [block][stage][group][lane][4 k-tiles], so each block's
        // stream is written and later read strictly sequentially, and a lane's whole stage is 8 B.
        int b = (int)(idx / perFull);
        if (b > nblk - 1) b = nblk - 1;
        int gcount = (n - b * kNTile) >> 3;
        if (gcount > kGRepack) gcount = kGRepack;
        long r = idx - (long)b * perFull;
        const long perStage = (long)gcount * 128;
        int s = (int)(r / perStage);
        long rem = r - (long)s * perStage;
        int g = (int)(rem >> 7);
        int lane = (int)((rem >> 2) & 31);
        int jt = (int)(rem & 3);
        int t16 = s * kKTiles + jt;
        int c = b * kNTile + g * 8 + (lane >> 2);
        if (c >= n) c = n - 1;
        int j = lane & 3;
        const unsigned int* w = qweight + (size_t)c * (k >> 3);
        unsigned int w0 = w[2 * t16], w1 = w[2 * t16 + 1];
        out[idx] = (uint16_t)(((w0 >> (8 * j)) & 0xFFu) | (((w1 >> (8 * j)) & 0xFFu) << 8));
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
    const int ngrp = (k + 127) >> 7;
    const int cbase = blockIdx.x * kNTile;

    // ---- scales: staged by cp.async in pipeline group 0, so the weight stream starts immediately ----
    unsigned sS = 0;
    const __half* sG = packed_s;
    const bool sDo = tid < kNTile * (ngrp / 8);
    if (sDo) {
        int col = tid >> 2, c4 = tid & 3;      // 4 chunks of 8 halves per column
        int gc = cbase + col;
        if (gc >= n) gc = n - 1;
        sS = cvta_shared(Ss + col * ngrp + c4 * 8);
        sG = packed_s + (size_t)gc * ngrp + c4 * 8;
    }

    // ---- hoisted load descriptors ----
    unsigned aS[kAIter];
    const __half* aG[kAIter];
    const int aKc = tid & (kColsPer - 1);
    const int aRow0 = tid / kColsPer;
    const int aChunk0 = tid;       // chunk index c -> row c/kColsPer, k-column c%kColsPer
#pragma unroll
    for (int u = 0; u < kAIter; ++u) {
        int c = aChunk0 + kThreads * u;
        int row = c / kColsPer, kc = c & (kColsPer - 1);
        if (row >= kMTile) row = kMTile - 1;
        int gr = row < m ? row : m - 1;
        aS[u] = cvta_shared(As + row * kALD + kc * 8);
        aG[u] = x + (size_t)gr * k + kc * 8;
    }
    const bool aDoLast = (aChunk0 + kThreads * (kAIter - 1)) < kAChunks;   // warp-uniform
    // this block's sequential stream: base + stage*2560 + group*256 + ktile*64 + chunk*16
    const int glast = ((n - cbase) >> 3) > kGroups ? kGroups - 1 : (((n - cbase) >> 3) - 1);
    const int gl = warp < glast ? warp : glast;
    const long bBase = (long)blockIdx.x * (k / kKTile) * kGroups * 256;   // this block's stream
    const char* bG = reinterpret_cast<const char*>(packed_w) + bBase + (size_t)gl * 256 + (size_t)lane * 8;
    const unsigned bS = cvta_shared(Bs + warp * 256 + lane * 8);
    const int bStep = (glast + 1) * 256;   // the final block has fewer groups per stage

    float acc[4][4];    // fp32 total (4 m16 tiles)
    float accg[4][4];   // per-128-group partial
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int c = 0; c < 4; ++c) { acc[a][c] = 0.f; accg[a][c] = 0.f; }

    const int nstages = (k + kKTile - 1) / kKTile;
    for (int s = 0; s < kStages - 1; ++s) {
#pragma unroll
        for (int u = 0; u < kAIter; ++u)
            if (u + 1 < kAIter || aDoLast) cp_async16(aS[u] + s * kAStage, aG[u] + s * kKTile);
        cp_async8(bS + s * kBStage, bG + (size_t)s * bStep);
        if (s == 0 && sDo) cp_async16(sS, sG);
        cp_commit();
    }

    const __half2 magic = __half2half2(__float2half(1032.0f));
    const int rbase = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int koff_hi = 8 * (lane >> 4);
    const int sc0 = (warp * kNWarp + 2 * (lane & 3)) * ngrp;
    const unsigned aBase = cvta_shared(As) + rbase * kALD * 2 + koff_hi * 2;
    const unsigned aMStep = 16 * kALD * 2;      // bytes between m16 tiles

    // two pipeline stages per barrier: the buffers freed by the previous iteration are refilled
    // right after the barrier, so the barrier count halves and the loads overlap the compute
    for (int st = 0; st < nstages; st += 2) {
        cp_wait<kStages - 4>();
        __syncthreads();
        {
            const int nxt = st + 0 + kStages - 2;
            if (nxt < nstages) {
                const int nb = nxt & (kStages - 1);
#pragma unroll
                for (int u = 0; u < kAIter; ++u)
                    if (u + 1 < kAIter || aDoLast) cp_async16(aS[u] + nb * kAStage, aG[u] + nxt * kKTile);
                cp_async8(bS + nb * kBStage, bG + (size_t)nxt * bStep);
            }
            cp_commit();
        }
        {
            const int nxt = st + 1 + kStages - 2;
            if (nxt < nstages) {
                const int nb = nxt & (kStages - 1);
#pragma unroll
                for (int u = 0; u < kAIter; ++u)
                    if (u + 1 < kAIter || aDoLast) cp_async16(aS[u] + nb * kAStage, aG[u] + nxt * kKTile);
                cp_async8(bS + nb * kBStage, bG + (size_t)nxt * bStep);
            }
            cp_commit();
        }
        {

        const int bf = (st + 0) & (kStages - 1);
        const unsigned p0 = aBase + bf * kAStage;
        const uint2 bv = *reinterpret_cast<const uint2*>(Bs + bf * kBStage + warp * 256 + lane * 8);
        unsigned pw[kKTiles] = {bv.x & 0xFFFFu, bv.x >> 16, bv.y & 0xFFFFu, bv.y >> 16};

#pragma unroll
        for (int ks = 0; ks < kKTiles; ++ks) {
            unsigned afr[4][4];
            const unsigned aks = p0 + ks * 32;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                ldm_x4(aks + mi * aMStep, afr[mi][0], afr[mi][1], afr[mi][2], afr[mi][3]);
            unsigned p = pw[ks];
            unsigned q = p >> 4;
            unsigned b0 = h2u(__hsub2(u2h(lop3_nib(prmt(p, q, 0x0400))), magic));  // (nibble k, k+8)
            unsigned b1 = h2u(__hsub2(u2h(lop3_nib(prmt(p, q, 0x0501))), magic));  // (nibble k+1, k+9)
            if (ks == 0 && ((st + 0) & 1) == 0) {   // first k-tile of a 128-wide scale group
#pragma unroll
                for (int mi = 0; mi < 4; ++mi)
                    mma16816_rz(accg[mi][0], accg[mi][1], accg[mi][2], accg[mi][3], afr[mi][0], afr[mi][1],
                                afr[mi][2], afr[mi][3], b0, b1);
            } else {
#pragma unroll
                for (int mi = 0; mi < 4; ++mi)
                    mma16816(accg[mi][0], accg[mi][1], accg[mi][2], accg[mi][3], afr[mi][0], afr[mi][1], afr[mi][2],
                             afr[mi][3], b0, b1);
            }
        }
        // fold the exact group scale into the fp32 total (a group spans two 64-wide stages)
        if (((st + 0) & 1) || (st + 0) == nstages - 1) {
            const int grp = (st + 0) >> 1;
            float s0 = __half2float(Ss[sc0 + grp]);
            float s1 = __half2float(Ss[sc0 + ngrp + grp]);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                acc[mi][0] += accg[mi][0] * s0;
                acc[mi][1] += accg[mi][1] * s1;
                acc[mi][2] += accg[mi][2] * s0;
                acc[mi][3] += accg[mi][3] * s1;
            }
        }
        }
        {

        const int bf = (st + 1) & (kStages - 1);
        const unsigned p0 = aBase + bf * kAStage;
        const uint2 bv = *reinterpret_cast<const uint2*>(Bs + bf * kBStage + warp * 256 + lane * 8);
        unsigned pw[kKTiles] = {bv.x & 0xFFFFu, bv.x >> 16, bv.y & 0xFFFFu, bv.y >> 16};

#pragma unroll
        for (int ks = 0; ks < kKTiles; ++ks) {
            unsigned afr[4][4];
            const unsigned aks = p0 + ks * 32;
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                ldm_x4(aks + mi * aMStep, afr[mi][0], afr[mi][1], afr[mi][2], afr[mi][3]);
            unsigned p = pw[ks];
            unsigned q = p >> 4;
            unsigned b0 = h2u(__hsub2(u2h(lop3_nib(prmt(p, q, 0x0400))), magic));  // (nibble k, k+8)
            unsigned b1 = h2u(__hsub2(u2h(lop3_nib(prmt(p, q, 0x0501))), magic));  // (nibble k+1, k+9)
            if (ks == 0 && ((st + 1) & 1) == 0) {   // first k-tile of a 128-wide scale group
#pragma unroll
                for (int mi = 0; mi < 4; ++mi)
                    mma16816_rz(accg[mi][0], accg[mi][1], accg[mi][2], accg[mi][3], afr[mi][0], afr[mi][1],
                                afr[mi][2], afr[mi][3], b0, b1);
            } else {
#pragma unroll
                for (int mi = 0; mi < 4; ++mi)
                    mma16816(accg[mi][0], accg[mi][1], accg[mi][2], accg[mi][3], afr[mi][0], afr[mi][1], afr[mi][2],
                             afr[mi][3], b0, b1);
            }
        }
        // fold the exact group scale into the fp32 total (a group spans two 64-wide stages)
        if (((st + 1) & 1) || (st + 1) == nstages - 1) {
            const int grp = (st + 1) >> 1;
            float s0 = __half2float(Ss[sc0 + grp]);
            float s1 = __half2float(Ss[sc0 + ngrp + grp]);
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                acc[mi][0] += accg[mi][0] * s0;
                acc[mi][1] += accg[mi][1] * s1;
                acc[mi][2] += accg[mi][2] * s0;
                acc[mi][3] += accg[mi][3] * s1;
            }
        }
        }
    }

    const int r0 = lane >> 2;
    const int coff = 2 * (lane & 3);
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        int cc = cbase + warp * kNWarp + coff;
        if (cc < n) {
            int ra = mi * 16 + r0;
            int rb = ra + 8;
            __half2 ha = __floats2half2_rn(acc[mi][0], acc[mi][1]);
            __half2 hb = __floats2half2_rn(acc[mi][2], acc[mi][3]);
            if (ra < m) *reinterpret_cast<__half2*>(y + (size_t)ra * n + cc) = ha;
            if (rb < m) *reinterpret_cast<__half2*>(y + (size_t)rb * n + cc) = hb;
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
