
// W4A16 GEMM specialised for m=64, n=11008, k=4096 (group 128). Only this file is editable.
//
// Warps are the scarce resource: with one warp per 8 columns the grid can only hold n/8 = 1376
// warps (9.7 per SM), which the profile showed leaves the kernel latency bound. So the 64 rows are
// split over blockIdx.x (two blocks of 32 rows), doubling the resident warps to 19.4 per SM; the
// two blocks of a column range are launched adjacently so they share the weight stream in L2.
// A block keeps 160 columns in 20 warps (8 columns each), stages x in shared (padded +8 so the
// ldmatrix reads are bank-conflict free) and streams weights once through a 10-stage cp.async
// pipeline of 32-k stages; each warp stages only its own weight group, so B needs no barrier.
// int4 -> fp16 dequant is exact (integer nibble-8 via PRMT + magic constant) and the per-128
// scale is folded into FP32 accumulators at each group boundary.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>

constexpr int W4_GROUP = 128;

namespace w4 {

constexpr int kMTile   = 32;                        // rows per block (m == 64 split in two)
constexpr int kNTile   = 160;                       // columns per block
constexpr int kKTile   = 32;                        // k per pipeline stage
constexpr int kStages  = 10;                        // cp.async stages
constexpr int kWarps   = 20;
constexpr int kThreads = kWarps * 32;
constexpr int kNWarp   = kNTile / kWarps;           // 8 columns per warp
constexpr int kALD     = kKTile + 8;                // padded row stride in halves
constexpr int kGroups  = kNTile / 8;                // 8-column groups per block
constexpr int kKTiles  = kKTile / 16;               // 16-wide k tiles per stage
constexpr int kBStage  = kGroups * kKTiles * 64;    // packed weight bytes per stage
constexpr int kAStage  = kMTile * kALD * 2;         // x bytes per stage
constexpr int kAChunks = kMTile * (kKTile / 8);     // 16 B cp.async chunks per A stage
constexpr int kAIter   = (kAChunks + kThreads - 1) / kThreads;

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
    const int ngrp = (k + 127) >> 7;
    const int cbase = blockIdx.y * kNTile;
    const int mbase = blockIdx.x * kMTile;

    for (int i = tid; i < kNTile * ngrp; i += kThreads) {
        int col = i / ngrp, g = i - col * ngrp;
        int gc = cbase + col;
        if (gc >= n) gc = n - 1;
        Ss[i] = packed_s[(size_t)gc * ngrp + g];
    }

    // ---- hoisted load descriptors ----
    int aG[kAIter];
    int aS[kAIter];
    const int aKc = tid & 3;
    const int aRow0 = tid >> 2;
#pragma unroll
    for (int u = 0; u < kAIter; ++u) {
        int row = aRow0 + 160 * u;
        if (row < kMTile) {
            int gr = mbase + row;
            if (gr >= m) gr = m - 1;
            aG[u] = gr * k + aKc * 8;
            aS[u] = row * kALD + aKc * 8;
        }
    }
    // B: each warp stages its own 8-column group, 2 k-tiles x 4 chunks = 8 chunks on lanes 0..7.
    const int ng8 = n >> 3;
    int bg = cbase / 8 + warp;
    if (bg >= ng8) bg = ng8 - 1;
    bg = bg * 64 + (lane & 3) * 16 + ((lane >> 2) & 1) * ng8 * 64;
    const int bS = warp * 128 + lane * 16;
    const bool bDo = lane < 8;
    const int bStep = kKTiles * ng8 * 64;

    float acc[2][4];    // fp32 total (2 m16 tiles)
    float accg[2][4];   // per-128-group partial
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int c = 0; c < 4; ++c) { acc[a][c] = 0.f; accg[a][c] = 0.f; }

    const int nstages = (k + kKTile - 1) / kKTile;
    for (int s = 0; s < kStages - 1; ++s) {
        __half* Ab = As + (size_t)s * (kMTile * kALD);
        char* Bb = Bs + (size_t)s * kBStage;
        const int k0 = s * kKTile;
#pragma unroll
        for (int u = 0; u < kAIter; ++u)
            if (aRow0 + 160 * u < kMTile) cp_async16(Ab + aS[u], x + aG[u] + k0);
        if (bDo) cp_async16(Bb + bS, reinterpret_cast<const char*>(packed_w) + bg + (size_t)s * bStep);
        cp_commit();
    }

    const __half2 magic = __half2half2(__float2half(1032.0f));
    const int rbase = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int koff_hi = 8 * (lane >> 4);
    const int cc = warp * kNWarp + 2 * (lane & 3);

    for (int st = 0; st < nstages; ++st) {
        cp_wait<kStages - 2>();
        __syncthreads();
        const int buf = st % kStages;
        const __half* Ab = As + (size_t)buf * (kMTile * kALD);
        const uint16_t* Bb = reinterpret_cast<const uint16_t*>(Bs + (size_t)buf * kBStage) + warp * 64;
        const int k0 = st * kKTile;
        const int rem = k - k0;
        const int nks = rem >= kKTile ? kKTiles : ((rem + 15) >> 4);

        unsigned pw[kKTiles];
#pragma unroll
        for (int ks = 0; ks < kKTiles; ++ks) pw[ks] = (unsigned)Bb[ks * 32 + lane];

#pragma unroll
        for (int ks = 0; ks < kKTiles; ++ks) {
            if (ks >= nks) break;
            unsigned afr[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                unsigned addr = cvta_shared(Ab + (mi * 16 + rbase) * kALD + ks * 16 + koff_hi);
                ldm_x4(addr, afr[mi][0], afr[mi][1], afr[mi][2], afr[mi][3]);
            }
            unsigned p = pw[ks];
            unsigned lo = p & 0x00000F0Fu;
            unsigned hi = (p >> 4) & 0x00000F0Fu;
            unsigned b0 = h2u(__hsub2(u2h(__byte_perm(lo, hi, 0x2420) | 0x64006400u), magic));
            unsigned b1 = h2u(__hsub2(u2h(__byte_perm(lo, hi, 0x2521) | 0x64006400u), magic));
#pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                mma16816(accg[mi][0], accg[mi][1], accg[mi][2], accg[mi][3], afr[mi][0], afr[mi][1], afr[mi][2],
                         afr[mi][3], b0, b1);
        }
        // end of a 128-wide scale group: fold the exact group scale into the fp32 total
        if ((st & 3) == 3 || st == nstages - 1) {
            const int grp = st >> 2;
            float s0 = __half2float(Ss[cc * ngrp + grp]);
            float s1 = __half2float(Ss[(cc + 1) * ngrp + grp]);
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                acc[mi][0] += accg[mi][0] * s0;
                acc[mi][1] += accg[mi][1] * s1;
                acc[mi][2] += accg[mi][2] * s0;
                acc[mi][3] += accg[mi][3] * s1;
#pragma unroll
                for (int c = 0; c < 4; ++c) accg[mi][c] = 0.f;
            }
        }
        const int nxt = st + kStages - 1;
        if (nxt < nstages) {
            __half* An = As + (size_t)(nxt % kStages) * (kMTile * kALD);
            char* Bn = Bs + (size_t)(nxt % kStages) * kBStage;
            const int kn = nxt * kKTile;
#pragma unroll
            for (int u = 0; u < kAIter; ++u)
                if (aRow0 + 160 * u < kMTile) cp_async16(An + aS[u], x + aG[u] + kn);
            if (bDo) cp_async16(Bn + bS, reinterpret_cast<const char*>(packed_w) + bg + (size_t)nxt * bStep);
        }
        cp_commit();
    }

    const int r0 = lane >> 2;
    const int coff = 2 * (lane & 3);
#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int col = cbase + warp * kNWarp + coff;
        if (col < n) {
            int ra = mbase + mi * 16 + r0;
            int rb = ra + 8;
            if (ra < m) {
                y[(size_t)ra * n + col] = __float2half_rn(acc[mi][0]);
                y[(size_t)ra * n + col + 1] = __float2half_rn(acc[mi][1]);
            }
            if (rb < m) {
                y[(size_t)rb * n + col] = __float2half_rn(acc[mi][2]);
                y[(size_t)rb * n + col + 1] = __float2half_rn(acc[mi][3]);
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
    const int mblk = (m + w4::kMTile - 1) / w4::kMTile;
    const dim3 grid(mblk, (n + w4::kNTile - 1) / w4::kNTile);
    w4a16_gemm_kernel<<<grid, w4::kThreads, shmem, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
