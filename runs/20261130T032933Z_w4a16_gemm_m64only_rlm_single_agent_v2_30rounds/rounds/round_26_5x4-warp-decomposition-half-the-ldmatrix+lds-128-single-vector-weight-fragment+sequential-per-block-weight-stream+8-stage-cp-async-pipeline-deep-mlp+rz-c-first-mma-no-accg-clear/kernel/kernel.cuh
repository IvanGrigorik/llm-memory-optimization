
// W4A16 GEMM specialised for m=64, n=11008, k=4096 (group 128). Only this file is editable.
//
// The remaining limit is the shared-memory/LSU path and the per-warp mma dependency chain, so the
// block is decomposed 5 column groups x 4 row groups (20 warps): warp (c,r) owns columns [16c,16c+16)
// and rows [16r,16r+16) of the M=64 tile. Each warp therefore issues ONE ldmatrix.x4 (not four) and
// two mmas per k-tile, which halves the ldmatrix traffic per block-k-tile (40 -> 20) and shortens the
// dependency chain, while warps/SM nearly doubles to 19.4 with no extra weight traffic (only the
// r==0 warps stage their column group's weights, and the other row groups read the same bytes).
// Weights are repacked (untimed prepare) as [block][stage][colgroup][lane][8 words], so a lane's whole
// stage of B is one 16 B vector: one cp.async16 to stage it and one LDS.128 to read it. They stream
// once from DRAM through an 8-stage cp.async pipeline; x is staged in shared with a +8 padding that
// keeps the ldmatrix reads bank-conflict free, and the scales are staged by cp.async in group 0 so
// nothing blocks the weight stream. int4 -> fp16 dequant is exact (nibble-8 via PRMT+LOP3+magic
// constant, 5 ops per fragment) and the per-128 scale is folded into FP32 accumulators at each group
// boundary, with the first mma of a group writing a zero C operand so no clearing is needed.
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
constexpr int kStages  = 8;                         // cp.async stages
constexpr int kWarps   = 20;                        // 5 column groups x 4 row groups
constexpr int kThreads = kWarps * 32;
constexpr int kColGrp  = 16;                        // columns per warp
constexpr int kRowGrp  = 16;                        // rows per warp
constexpr int kNG      = 2;                         // n8 tiles per warp
constexpr int kALD     = kKTile + 8;                // padded row stride in halves (conflict free)
constexpr int kGroups  = kNTile / 8;                // 8-column groups per block
constexpr int kCGrp    = kNTile / kColGrp;          // column groups per block
constexpr int kKTiles  = kKTile / 16;               // 16-wide k tiles per stage
constexpr int kBStage  = kCGrp * 32 * 16;           // packed weight bytes per stage
constexpr int kAStage  = kMTile * kALD * 2;         // x bytes per stage
constexpr int kColsPer = kKTile / 8;                // 16 B chunks per x row in a stage
constexpr int kAChunks = kMTile * kColsPer;         // 16 B cp.async chunks per A stage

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

// Repack int4 weights as [block][stage][colgroup][lane][8 words]: words 0..3 are the four k-tiles of
// the warp's first n8 group, words 4..7 those of its second, so a lane's whole stage is one 16 B
// vector. Word (.., w) holds the nibble pair of weight word 2*t16 byte lane%4 in its low byte and of
// word 2*t16+1 in its high byte, t16 = 4*stage + (w & 3).
__global__ void repack_w4a16_kernel(const unsigned int* __restrict__ qweight, unsigned int* __restrict__ packed_w,
                                    int n, int k) {
    const int nst = k >> 6;                       // stages of 64 k
    const int nblk = (n + kNTile - 1) / kNTile;
    const long perFull = (long)kCGrp * nst * 256;      // words in a full block's stream
    const long total = (long)(n >> 3) * nst * 128;     // == the packed buffer size
    const long stride = (long)gridDim.x * blockDim.x;
    uint16_t* out = reinterpret_cast<uint16_t*>(packed_w);
    for (long idx = (long)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        int b = (int)(idx / perFull);
        if (b > nblk - 1) b = nblk - 1;
        int cgcount = (n - b * kNTile + kColGrp - 1) / kColGrp;
        if (cgcount > kCGrp) cgcount = kCGrp;
        long r = idx - (long)b * perFull;
        const long perStage = (long)cgcount * 256;
        int s = (int)(r / perStage);
        long rem = r - (long)s * perStage;
        int cg = (int)(rem >> 8);
        int lane = (int)((rem >> 3) & 31);
        int w = (int)(rem & 7);
        int gg = b * kGroups + cg * 2 + (w >> 2);      // global 8-column group
        int col = gg * 8 + (lane >> 2);
        if (col >= n) col = n - 1;
        int t16 = s * kKTiles + (w & 3);
        int j = lane & 3;
        const unsigned int* wq = qweight + (size_t)col * (k >> 3);
        unsigned int w0 = wq[2 * t16], w1 = wq[2 * t16 + 1];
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
    const int cg = warp >> 2;            // column group: 16 columns
    const int rg = warp & 3;             // row group: 16 rows
    const int ngrp = (k + 127) >> 7;
    const int cbase = blockIdx.x * kNTile;

    // ---- scales: staged by cp.async in pipeline group 0 ----
    unsigned sS = 0;
    const __half* sG = packed_s;
    const bool sDo = tid < kNTile * (ngrp / 8);
    if (sDo) {
        int col = tid >> 2, c4 = tid & 3;
        int gc = cbase + col;
        if (gc >= n) gc = n - 1;
        sS = cvta_shared(Ss + col * ngrp + c4 * 8);
        sG = packed_s + (size_t)gc * ngrp + c4 * 8;
    }
    // ---- x: one 16 B chunk per thread ----
    unsigned aS = 0;
    const __half* aG = x;
    const bool aDo = tid < kAChunks;
    if (aDo) {
        int row = tid >> 3, kc = tid & 7;
        int gr = row < m ? row : m - 1;
        aS = cvta_shared(As + row * kALD + kc * 8);
        aG = x + (size_t)gr * k + kc * 8;
    }
    // ---- weights: the rg == 0 warp of each column group stages its 512 B ----
    const int cgLast = ((n - cbase) + kColGrp - 1) / kColGrp > kCGrp ? kCGrp - 1
                                                                    : (((n - cbase) + kColGrp - 1) / kColGrp - 1);
    const int cgUsed = cg < cgLast ? cg : cgLast;
    const bool bDo = (rg == 0);
    const long bBase = (long)blockIdx.x * (k / kKTile) * kCGrp * 512;   // this block's stream
    const char* bG = reinterpret_cast<const char*>(packed_w) + bBase + (size_t)cgUsed * 512 + (size_t)lane * 16;
    const unsigned bS = cvta_shared(Bs + cg * 512 + lane * 16);
    const int bStep = (cgLast + 1) * 512;   // the final block has fewer column groups per stage

    float acc[kNG][4];    // fp32 total
    float accg[kNG][4];   // per-128-group partial
#pragma unroll
    for (int a = 0; a < kNG; ++a)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[a][c] = 0.f;

    const int nstages = (k + kKTile - 1) / kKTile;
    for (int s = 0; s < kStages - 1; ++s) {
        if (aDo) cp_async16(aS + s * kAStage, aG + s * kKTile);
        if (bDo) cp_async16(bS + s * kBStage, bG + (size_t)s * bStep);
        if (s == 0 && sDo) cp_async16(sS, sG);
        cp_commit();
    }

    const __half2 magic = __half2half2(__float2half(1032.0f));
    const int rbase = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int koff_hi = 8 * (lane >> 4);
    const int sc0 = (cg * kColGrp + 2 * (lane & 3)) * ngrp;
    const unsigned aBase = cvta_shared(As) + (rg * kRowGrp + rbase) * kALD * 2 + koff_hi * 2;
    const unsigned aMStep = 16 * kALD * 2;

    for (int st = 0; st < nstages; ++st) {
        cp_wait<kStages - 2>();
        __syncthreads();
        const int bf = st & (kStages - 1);
        const unsigned p0 = aBase + bf * kAStage;
        const uint4 bvv = *reinterpret_cast<const uint4*>(Bs + bf * kBStage + cg * 512 + lane * 16);
        unsigned pw[kNG][kKTiles] = {{bvv.x & 0xFFFFu, bvv.x >> 16, bvv.y & 0xFFFFu, bvv.y >> 16},
                                     {bvv.z & 0xFFFFu, bvv.z >> 16, bvv.w & 0xFFFFu, bvv.w >> 16}};

#pragma unroll
        for (int ks = 0; ks < kKTiles; ++ks) {
            unsigned afr[4];
            ldm_x4(p0 + ks * 32, afr[0], afr[1], afr[2], afr[3]);
#pragma unroll
            for (int nt = 0; nt < kNG; ++nt) {
                unsigned p = pw[nt][ks];
                unsigned q = p >> 4;
                unsigned b0 = h2u(__hsub2(u2h(lop3_nib(prmt(p, q, 0x0400))), magic));  // (nibble k, k+8)
                unsigned b1 = h2u(__hsub2(u2h(lop3_nib(prmt(p, q, 0x0501))), magic));  // (nibble k+1, k+9)
                if (ks == 0 && (st & 1) == 0) {   // first k-tile of a 128-wide scale group
                    mma16816_rz(accg[nt][0], accg[nt][1], accg[nt][2], accg[nt][3], afr[0], afr[1], afr[2], afr[3],
                                b0, b1);
                } else {
                    mma16816(accg[nt][0], accg[nt][1], accg[nt][2], accg[nt][3], afr[0], afr[1], afr[2], afr[3], b0,
                             b1);
                }
            }
        }
        // fold the exact group scale into the fp32 total (a group spans two 64-wide stages)
        if ((st & 1) || st == nstages - 1) {
            const int grp = st >> 1;
            const int gi = grp < ngrp ? grp : ngrp - 1;
            float s0[kNG], s1[kNG];
#pragma unroll
            for (int nt = 0; nt < kNG; ++nt) {
                s0[nt] = __half2float(Ss[sc0 + nt * 8 * ngrp + gi]);
                s1[nt] = __half2float(Ss[sc0 + nt * 8 * ngrp + ngrp + gi]);
            }
#pragma unroll
            for (int nt = 0; nt < kNG; ++nt) {
                acc[nt][0] += accg[nt][0] * s0[nt];
                acc[nt][1] += accg[nt][1] * s1[nt];
                acc[nt][2] += accg[nt][2] * s0[nt];
                acc[nt][3] += accg[nt][3] * s1[nt];
            }
        }
        const int nxt = st + kStages - 1;
        if (nxt < nstages) {
            const int nb = nxt & (kStages - 1);
            if (aDo) cp_async16(aS + nb * kAStage, aG + nxt * kKTile);
            if (bDo) cp_async16(bS + nb * kBStage, bG + (size_t)nxt * bStep);
        }
        cp_commit();
    }

    const int r0 = rg * kRowGrp + (lane >> 2);
    const int coff = 2 * (lane & 3);
#pragma unroll
    for (int nt = 0; nt < kNG; ++nt) {
        int cc = cbase + cg * kColGrp + nt * 8 + coff;
        if (cc < n) {
            int rb = r0 + 8;
            __half2 ha = __floats2half2_rn(acc[nt][0], acc[nt][1]);
            __half2 hb = __floats2half2_rn(acc[nt][2], acc[nt][3]);
            if (r0 < m) *reinterpret_cast<__half2*>(y + (size_t)r0 * n + cc) = ha;
            if (rb < m) *reinterpret_cast<__half2*>(y + (size_t)rb * n + cc) = hb;
        }
    }
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const long total = (long)(n >> 3) * (k >> 6) * 128;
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
