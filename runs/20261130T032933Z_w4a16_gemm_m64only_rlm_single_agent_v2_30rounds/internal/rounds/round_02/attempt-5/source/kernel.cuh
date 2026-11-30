
// W4A16 GEMM specialised for m=64, n=11008, k=4096 (group 128). Only this file is editable.
//
// Weights are repacked (untimed prepare) into an mma-fragment friendly int4 layout, streamed
// once from DRAM through a 7-stage cp.async pipeline, dequantised in registers with PRMT +
// magic-constant trick and consumed by mma.m16n8k16. x (0.5 MB) stays resident in shared memory.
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
constexpr int kStages  = 7;                         // cp.async stages
constexpr int kWarps   = 5;
constexpr int kThreads = kWarps * 32;
constexpr int kNWarp   = kNTile / kWarps;           // 16 columns per warp
constexpr int kNG      = kNWarp / 8;                // n8 tiles per warp
constexpr int kALD     = kKTile + 8;                // padded row stride in halves (conflict free)
constexpr int kGroups  = kNTile / 8;                // 8-column groups per block
constexpr int kKTiles  = kKTile / 16;               // 16-wide k tiles per stage
constexpr int kBStage  = kGroups * kKTiles * 64;    // packed weight bytes per stage
constexpr int kAStage  = kMTile * kALD * 2;         // x bytes per stage

__device__ __forceinline__ unsigned cvta_shared(const void* p) {
    return (unsigned)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void cp_async16(void* s, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(cvta_shared(s)), "l"(g));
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
__device__ __forceinline__ __half2 u2h(unsigned u) { __half2 h; memcpy(&h, &u, 4); return h; }
__device__ __forceinline__ unsigned h2u(__half2 h) { unsigned u; memcpy(&u, &h, 4); return u; }

// Fill pipeline stage buffer `buf` with k-tile number `st`.
__device__ __forceinline__ void load_stage(int buf, int st, int tid, const __half* __restrict__ x,
                                           const unsigned int* __restrict__ packed_w, __half* As, char* Bs,
                                           int cbase, int m, int n, int k) {
    const int k0 = st * kKTile;
    __half* Ab = As + (size_t)buf * (kMTile * kALD);
    char* Bb = Bs + (size_t)buf * kBStage;
    const int aChunks = kMTile * (kKTile / 8);
    for (int i = tid; i < aChunks; i += kThreads) {
        int row = i >> 3, kc = i & 7;
        int gr = row < m ? row : m - 1;
        int kk = k0 + kc * 8;
        __half* d = Ab + row * kALD + kc * 8;
        if (kk + 8 <= k) {
            cp_async16(d, x + (size_t)gr * k + kk);
        } else {
            *reinterpret_cast<uint4*>(d) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    const int bChunks = kGroups * 16;   // per group: 4 k-tiles x 4 chunks of 16 B
    const int gbase = cbase >> 3;
    const int ng = n >> 3;
    const int nt16 = k >> 4;
    const int t16base = k0 >> 4;
    for (int i = tid; i < bChunks; i += kThreads) {
        int g = i >> 4, r = i & 15;
        int kt = r >> 2, sc = r & 3;
        int gg = gbase + g;
        if (gg >= ng) gg = ng - 1;
        int t16 = t16base + kt;
        if (t16 >= nt16) t16 = nt16 - 1;
        const char* src = reinterpret_cast<const char*>(packed_w) + ((size_t)t16 * ng + gg) * 64 + sc * 16;
        cp_async16(Bb + i * 16, src);
    }
}

// Repack int4 weights into fragment order: [(n/8)][k/16][64B]; inside a 64B block byte 2*t' holds
// the nibble pair of word (2*t16) byte (t'%4), byte 2*t'+1 the pair of word (2*t16+1).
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
    __half2* Ss = reinterpret_cast<__half2*>(Bs + (size_t)kStages * kBStage);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ngrp = (k + 127) >> 7;
    const int cbase = blockIdx.x * kNTile;

    for (int i = tid; i < kNTile * ngrp; i += kThreads) {
        int col = i / ngrp, g = i - col * ngrp;
        int gc = cbase + col;
        if (gc >= n) gc = n - 1;
        Ss[i] = __half2half2(packed_s[(size_t)gc * ngrp + g]);
    }

    float acc[4][kNG][4];    // fp32 total
    float accg[4][kNG][4];   // per-128-group partial (scaled once, in fp32)
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int b = 0; b < kNG; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) { acc[a][b][c] = 0.f; accg[a][b][c] = 0.f; }

    const int nstages = (k + kKTile - 1) / kKTile;
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < nstages) load_stage(s, s, tid, x, packed_w, As, Bs, cbase, m, n, k);
        cp_commit();
    }

    const __half2 magic = __half2half2(__float2half(1032.0f));
    const int rbase = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int koff_hi = 8 * (lane >> 4);
    const int colInGrp = lane >> 2;

    for (int st = 0; st < nstages; ++st) {
        cp_wait<kStages - 2>();
        __syncthreads();
        const int buf = st % kStages;
        const __half* Ab = As + (size_t)buf * (kMTile * kALD);
        const uint16_t* Bb = reinterpret_cast<const uint16_t*>(Bs + (size_t)buf * kBStage);
        const int k0 = st * kKTile;

        const int rem = k - k0;
        const int nks = rem >= kKTile ? kKTiles : ((rem + 15) >> 4);
        for (int ks = 0; ks < nks; ++ks) {
            unsigned afr[4][4];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                unsigned addr = cvta_shared(Ab + (mi * 16 + rbase) * kALD + ks * 16 + koff_hi);
                ldm_x4(addr, afr[mi][0], afr[mi][1], afr[mi][2], afr[mi][3]);
            }
            unsigned bfr[kNG][2];
#pragma unroll
            for (int nt = 0; nt < kNG; ++nt) {
                const int g = warp * kNG + nt;
                unsigned p = (unsigned)Bb[(g * kKTiles + ks) * 32 + lane];  // lane == (colInGrp*4 + ktig)
                unsigned lo = p & 0x00000F0Fu;   // low nibbles of the two bytes -> 16-bit halves
                unsigned hi = (p >> 4) & 0x00000F0Fu;
                unsigned t0 = __byte_perm(lo, hi, 0x2420) | 0x64006400u;
                unsigned t1 = __byte_perm(lo, hi, 0x2521) | 0x64006400u;
                bfr[nt][0] = h2u(__hsub2(u2h(t0), magic));   // exact (nibble - 8), no fp16 rounding
                bfr[nt][1] = h2u(__hsub2(u2h(t1), magic));
            }
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int nt = 0; nt < kNG; ++nt)
                    mma16816(accg[mi][nt][0], accg[mi][nt][1], accg[mi][nt][2], accg[mi][nt][3], afr[mi][0],
                             afr[mi][1], afr[mi][2], afr[mi][3], bfr[nt][0], bfr[nt][1]);
        }
        // end of a 128-wide scale group: fold the (exact) group scale into the fp32 total
        if ((st & 1) || st == nstages - 1) {
            const int grp = st >> 1;
            float s0[kNG], s1[kNG];   // accumulator lane->column map is 2*(lane&3), +1
#pragma unroll
            for (int nt = 0; nt < kNG; ++nt) {
                s0[nt] = __low2float(Ss[(warp * kNWarp + nt * 8 + 2 * (lane & 3)) * ngrp + grp]);
                s1[nt] = __low2float(Ss[(warp * kNWarp + nt * 8 + 2 * (lane & 3) + 1) * ngrp + grp]);
            }
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int nt = 0; nt < kNG; ++nt) {
                    acc[mi][nt][0] += accg[mi][nt][0] * s0[nt];
                    acc[mi][nt][1] += accg[mi][nt][1] * s1[nt];
                    acc[mi][nt][2] += accg[mi][nt][2] * s0[nt];
                    acc[mi][nt][3] += accg[mi][nt][3] * s1[nt];
#pragma unroll
                    for (int c = 0; c < 4; ++c) accg[mi][nt][c] = 0.f;
                }
        }
        const int nxt = st + kStages - 1;
        if (nxt < nstages) load_stage(nxt % kStages, nxt, tid, x, packed_w, As, Bs, cbase, m, n, k);
        cp_commit();
    }

    const int r0 = lane >> 2;
    const int coff = 2 * (lane & 3);
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
#pragma unroll
        for (int nt = 0; nt < kNG; ++nt) {
            int cc = cbase + warp * kNWarp + nt * 8 + coff;
            if (cc < n) {
                int ra = mi * 16 + r0;
                int rb = ra + 8;
                if (ra < m) {
                    y[(size_t)ra * n + cc] = __float2half_rn(acc[mi][nt][0]);
                    y[(size_t)ra * n + cc + 1] = __float2half_rn(acc[mi][nt][1]);
                }
                if (rb < m) {
                    y[(size_t)rb * n + cc] = __float2half_rn(acc[mi][nt][2]);
                    y[(size_t)rb * n + cc + 1] = __float2half_rn(acc[mi][nt][3]);
                }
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
                         (size_t)w4::kNTile * ngrp * 4;
    static bool init = false;
    if (!init) {
        cudaFuncSetAttribute(w4a16_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem);
        init = true;
    }
    const int grid = (n + w4::kNTile - 1) / w4::kNTile;
    w4a16_gemm_kernel<<<grid, w4::kThreads, shmem, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
