
// W4A16 GEMM, m=64 / n=11008 / k=4096.  Tensor cores.
// Block tile 64 rows x 64 columns, 16 warps: warp rg=w>>2 owns m16 row tile rg, warp
// cg=w&3 owns the n16 column pair at 16*cg.  46080 B of shared memory, so two blocks
// (32 warps) are resident per SM.
// The activation tile has 3 stages and the decoded weight tile 2, which allows a single
// __syncthreads per k-step: the activation refill goes to stage (st+2)%3, neither the stage
// being read nor the next one, while the weight decode fills the stage the next step reads.
// All per-step address arithmetic is replaced by pointers/offsets hoisted out of the loop
// and advanced by constants, and the packed weight words live in eight compile-time
// indexed register slots (a runtime-indexed array spilled to local memory) prefetched eight
// k-steps ahead.  The scale pairs of each 128-wide k group are prefetched into registers one
// step before they are applied, from a group-major packed_s.
// Nibbles become fp16 integers with one XOR per word (nibble-8 == sign extension of
// nibble^8), and the fp16 group scale is applied in fp32 between groups.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

constexpr int W4_GROUP = 128;

namespace w4 {

constexpr int BM = 64;
constexpr int BN = 80;         // columns per block -> 138 blocks = one per SM -> 172 blocks for n = 11008
constexpr int BK = 64;         // k per step
constexpr int SA = 3;          // stages for the activation tile
constexpr int SW = 2;          // stages for the decoded weight tile
constexpr int NWARPS = 20;  // 4 m16 row tiles x 5 n16 column pairs
constexpr int NTHREADS = 32 * NWARPS;
constexpr int A_STRIDE = 72;   // 64 k halves + 8 pad: 9 x 16 B rows, conflict free ldmatrix
constexpr int W_STRIDE = 72;
constexpr int A_TILE = BM * A_STRIDE;
constexpr int W_TILE = BN * W_STRIDE;
constexpr int NT = 2;          // n8 accumulator tiles per warp
constexpr int NP = 1;          // n16 pairs per warp
constexpr int WCOL = 1;        // one packed weight word per thread
constexpr int NLOAD = BN * 8;  // threads that stage A and decode W
constexpr int SMEM_HALVES = SA * A_TILE + SW * W_TILE;
constexpr int SMEM_BYTES = SMEM_HALVES * 2;
constexpr int B_PAIR_STRIDE = 16 * W_STRIDE * 2;
constexpr int NSLOT = 8;

// packed weight words held by value so they stay in registers
struct WW {
    unsigned int w[WCOL];
};

// the scale pairs this warp needs for one 128-wide k group
struct SC {
    __half2 h[NT];
};

__device__ __forceinline__ uint32_t sm_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// Both operands are shared as [row][k] with k contiguous, so plain ldmatrix already
// yields the fragments mma.m16n8k16 expects.
__device__ __forceinline__ void ldm_x4(uint32_t addr, uint32_t* d) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(addr));
}

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// one k-step: ldmatrix operands then the mma chain, optionally closing a scale group
template <bool APPLY>
__device__ __forceinline__ void compute_step(uint32_t aBase, uint32_t bBase, int sa, int sw, int coff,
                                             float accG[NT][4], float accR[NT][4], SC sc, int lane) {
    const uint32_t aSt = aBase + (uint32_t)sa * (A_TILE * 2);
    const uint32_t bSt = bBase + (uint32_t)sw * (W_TILE * 2);
    uint32_t afrag[2][4];
    uint32_t bfrag[2][NP][4];
    ldm_x4(aSt, afrag[0]);
#pragma unroll
    for (int j = 0; j < NP; ++j) ldm_x4(bSt + j * B_PAIR_STRIDE, bfrag[0][j]);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        const int cur = kk & 1;
        if (kk < 3) {
            ldm_x4(aSt + (kk + 1) * 32, afrag[cur ^ 1]);
#pragma unroll
            for (int j = 0; j < NP; ++j) ldm_x4(bSt + (kk + 1) * 32 + j * B_PAIR_STRIDE, bfrag[cur ^ 1][j]);
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const uint32_t* bp = bfrag[cur][nt >> 1];
            const int off = (nt & 1) * 2;
            mma16816(accG[nt], afrag[cur], bp[off], bp[off + 1]);
        }
    }
    if (APPLY) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const float2 s2 = __half22float2(sc.h[nt]);
            accR[nt][0] = fmaf(s2.x, accG[nt][0], accR[nt][0]);
            accR[nt][1] = fmaf(s2.y, accG[nt][1], accR[nt][1]);
            accR[nt][2] = fmaf(s2.x, accG[nt][2], accR[nt][2]);
            accR[nt][3] = fmaf(s2.y, accG[nt][3], accR[nt][3]);
            accG[nt][0] = 0.f; accG[nt][1] = 0.f; accG[nt][2] = 0.f; accG[nt][3] = 0.f;
        }
    }
}

// gather this warp's scale pairs for one 128-wide k group.  scPtr carries the warp's column
// base; the last block's padding columns lie past packed_s, so a pair is only loaded as a
// half2 when both of its columns exist (those accumulators are never stored).
__device__ __forceinline__ SC load_scales_direct(const __half* __restrict__ scPtr, int n, int colBase, int g) {
    SC r;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int col = colBase + nt * 8;
        if (col + 1 < n) {
            r.h[nt] = __ldg(reinterpret_cast<const __half2*>(scPtr + (std::size_t)g * n + nt * 8));
        } else {
            const __half one = __ldg(scPtr + (std::size_t)g * n + nt * 8 - (col < n ? 0 : (col - (n - 1))));
            r.h[nt] = __halves2half2(one, __ushort_as_half((unsigned short)0));
        }
    }
    return r;
}

// transpose the per-128-k scales to [group][column] so a column pair of an n8 tile is one
// aligned 4 B load
__global__ void pack_scales_kernel(const __half* __restrict__ scales, __half* __restrict__ packed_s, int n,
                                   int ng) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * ng) return;
    const int c = idx / ng;
    const int g = idx - c * ng;
    packed_s[(std::size_t)g * n + c] = scales[idx];
}

}  // namespace w4

__global__ void __launch_bounds__(w4::NTHREADS, 1)
w4a16_gemm_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ pw,
                  const __half* __restrict__ ps, __half* __restrict__ y, int m, int n, int k) {
    extern __shared__ __half smem[];
    __half* As = smem;
    __half* Ws = As + w4::SA * w4::A_TILE;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = warp / 5;        // m16 row tile (0..3)
    const int cg = warp - 5 * rg;   // n16 column pair (0..4)
    const int coff = 16 * cg;
    const int n0 = blockIdx.x * w4::BN;
    const int ng = k / W4_GROUP;
    const int kw = k / 8;
    const int num_k = (k + w4::BK - 1) / w4::BK;

    // ---- hoisted activation staging state: one 16 B chunk per thread ----
    const int arow = (tid >> 3) & 63;   // 0..63
    const int ach = tid & 7;            // 16 B chunk within the k step
    const bool aact = (tid < w4::NLOAD);
    const bool aok = aact && (arow < m);
    const __half* aPtr = x + (std::size_t)(aok ? arow : 0) * k + ach * 8;
    int aAvail = aok ? (k - ach * 8) : 0;  // halves left in this row from aPtr   // halves left in this row from aPtr
    const uint32_t aSmBase = w4::sm_addr(As + (aact ? arow : 0) * w4::A_STRIDE + ach * 8);

    // ---- hoisted weight prefetch state: one packed word per thread per 64 columns ----
    const int wrow = tid >> 3;          // 0..63
    const int wo = tid & 7;             // word within the 8-word k step
    // BN = 64 with 512 threads needs exactly one packed word per thread
    const bool wok0 = aact && (n0 + wrow < n);
    const unsigned int* wPtr0 = pw + (std::size_t)(n0 + (aact ? wrow : 0)) * kw + wo;

    w4::WW slot[w4::NSLOT];
#pragma unroll
    for (int j = 0; j < w4::NSLOT; ++j) slot[j].w[0] = (wok0 && j < num_k) ? wPtr0[j * 8] : 0u;
    wPtr0 += w4::NSLOT * 8;

    // decode step 0 into stage 0.  Only the first NLOAD threads decode: with 640 threads the
    // remaining ones would write at wrow = tid>>3 >= 80, past the 80-column weight tile.
    // Padding columns get zero weights, so every shared word of the tile is written.
    if (aact) {
        const int row = wrow;
#pragma unroll
        for (int c = 0; c < w4::WCOL; ++c) {
            const unsigned int w = slot[0].w[c] ^ 0x88888888u;  // nibble^8 sign-extends to nibble-8
            uint4 out;
            unsigned int* o = reinterpret_cast<unsigned int*>(&out);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int v0 = (int)(w << (28 - 8 * j)) >> 28;
                const int v1 = (int)(w << (24 - 8 * j)) >> 28;
                const __half2 h2 = __halves2half2(__int2half_rn(v0), __int2half_rn(v1));
                o[j] = *reinterpret_cast<const unsigned int*>(&h2);
            }
            *reinterpret_cast<uint4*>(Ws + (row + 64 * c) * w4::W_STRIDE + wo * 8) = out;
        }
    }
    if (aact) {
        slot[0].w[0] = (wok0 && w4::NSLOT < num_k) ? wPtr0[0] : 0u;
        wPtr0 += 8;
    }

    // issue the first two activation tiles
    {
        int sz = aAvail >= 8 ? 16 : (aAvail > 0 ? aAvail * 2 : 0);
        if (aact)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(aSmBase), "l"(aPtr), "r"(sz));
        asm volatile("cp.async.commit_group;\n" ::);
        const __half* p = aPtr + w4::BK;
        const int av = aAvail - w4::BK;
        sz = av >= 8 ? 16 : (av > 0 ? av * 2 : 0);
        if (aact)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(aSmBase + w4::A_TILE * 2),
                         "l"(p), "r"(sz));
        asm volatile("cp.async.commit_group;\n" ::);
        aPtr += 2 * w4::BK;
        aAvail -= 2 * w4::BK;
    }
    int aStage = 2;  // next activation tile goes to stage 2

    float accR[w4::NT][4];
    float accG[w4::NT][4];
#pragma unroll
    for (int i = 0; i < w4::NT; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) { accR[i][j] = 0.f; accG[i][j] = 0.f; }

    const uint32_t aBase = w4::sm_addr(As + (16 * rg + (lane & 15)) * w4::A_STRIDE + (lane >> 4) * 8);
    const uint32_t bBase =
        w4::sm_addr(Ws + (coff + (lane & 7) + 8 * (lane >> 4)) * w4::W_STRIDE + 8 * ((lane >> 3) & 1));
    // this warp's column base; the two n8 tiles add 0 and 8
    const int scBase = n0 + coff + 2 * (lane & 3);
    const __half* scPtr = ps + (std::size_t)scBase;

    int i = 0;
    for (; i + w4::NSLOT <= num_k; i += w4::NSLOT) {
        // the four 128-wide groups this unrolled block touches, prefetched together
        w4::SC sc[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) sc[q] = w4::load_scales_direct(scPtr, n, (i >> 1) + q);
#pragma unroll
        for (int j = 0; j < w4::NSLOT; ++j) {
            const int st = i + j;
            const int jn = (j + 1) & 7;
            asm volatile("cp.async.wait_group 1;\n" ::);
            __syncthreads();

            // activation tile for step st+2
            if (aact) {
                int sz = aAvail >= 8 ? 16 : (aAvail > 0 ? aAvail * 2 : 0);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(
                                 aSmBase + (uint32_t)aStage * (w4::A_TILE * 2)),
                             "l"(aPtr), "r"(sz));
            }
            aPtr += w4::BK;
            aAvail -= w4::BK;
            aStage = (aStage == w4::SA - 1) ? 0 : aStage + 1;
            // decode the weights of step st+1 and refill that slot for step st+9
            if (aact && st + 1 < num_k) {
                const int row = wrow;
#pragma unroll
                for (int c = 0; c < w4::WCOL; ++c) {
                    const unsigned int w = slot[jn].w[c] ^ 0x88888888u;
                    uint4 out;
                    unsigned int* o = reinterpret_cast<unsigned int*>(&out);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int v0 = (int)(w << (28 - 8 * q)) >> 28;
                        const int v1 = (int)(w << (24 - 8 * q)) >> 28;
                        const __half2 h2 = __halves2half2(__int2half_rn(v0), __int2half_rn(v1));
                        o[q] = *reinterpret_cast<const unsigned int*>(&h2);
                    }
                    *reinterpret_cast<uint4*>(Ws + ((st + 1) & 1) * w4::W_TILE +
                                              (row + 64 * c) * w4::W_STRIDE + wo * 8) = out;
                }
                if (st + 9 < num_k) {
                    slot[jn].w[0] = wok0 ? wPtr0[0] : 0u;
                    wPtr0 += 8;
                }
            }
            asm volatile("cp.async.commit_group;\n" ::);

            if (j & 1) {  // odd steps close group (st-1)/2
                w4::compute_step<true>(aBase, bBase, st % w4::SA, st & 1, coff, accG, accR, sc[(j - 1) >> 1],
                                       lane);
            } else {
                w4::compute_step<false>(aBase, bBase, st % w4::SA, st & 1, coff, accG, accR, sc[0], lane);
            }
        }
    }
    // tail (not taken for k = 4096): same arithmetic, no register pipelining
    for (; i < num_k; ++i) {
        const w4::SC scT = w4::load_scales_direct(scPtr, n, scBase, i >> 1);
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
        if (aact) {
            int sz = aAvail >= 8 ? 16 : (aAvail > 0 ? aAvail * 2 : 0);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(
                             aSmBase + (uint32_t)aStage * (w4::A_TILE * 2)),
                         "l"(aPtr), "r"(sz));
        }
        aPtr += w4::BK;
        aAvail -= w4::BK;
        aStage = (aStage == w4::SA - 1) ? 0 : aStage + 1;
        if (aact && i + 1 < num_k) {
            const unsigned int w0 = wok0 ? wPtr0[0] : 0u;
            wPtr0 += 8;
            const int row = wrow;
#pragma unroll
            for (int c = 0; c < w4::WCOL; ++c) {
                const unsigned int w = w0 ^ 0x88888888u;
                uint4 out;
                unsigned int* o = reinterpret_cast<unsigned int*>(&out);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int v0 = (int)(w << (28 - 8 * q)) >> 28;
                    const int v1 = (int)(w << (24 - 8 * q)) >> 28;
                    const __half2 h2 = __halves2half2(__int2half_rn(v0), __int2half_rn(v1));
                    o[q] = *reinterpret_cast<const unsigned int*>(&h2);
                }
                *reinterpret_cast<uint4*>(Ws + ((i + 1) & 1) * w4::W_TILE +
                                          (row + 64 * c) * w4::W_STRIDE + wo * 8) = out;
            }
        }
        asm volatile("cp.async.commit_group;\n" ::);
        if (i & 1) {
            w4::compute_step<true>(aBase, bBase, i % w4::SA, i & 1, coff, accG, accR, scT, lane);
        } else {
            w4::compute_step<false>(aBase, bBase, i % w4::SA, i & 1, coff, accG, accR, scT, lane);
        }
    }

    if (num_k & 1) {  // close the trailing scale group when num_k is odd
#pragma unroll
        for (int nt = 0; nt < w4::NT; ++nt) {
            const int col = scBase + nt * 8;
            const float2 s2 = __half22float2(
                (col + 1 < n)
                    ? __ldg(reinterpret_cast<const __half2*>(scPtr + (std::size_t)(num_k >> 1) * n + nt * 8))
                    : __halves2half2(__ldg(scPtr + (std::size_t)(num_k >> 1) * n + nt * 8 - (col - (n - 1))),
                                     __ushort_as_half((unsigned short)0)));
            accR[nt][0] = fmaf(s2.x, accG[nt][0], accR[nt][0]);
            accR[nt][1] = fmaf(s2.y, accG[nt][1], accR[nt][1]);
            accR[nt][2] = fmaf(s2.x, accG[nt][2], accR[nt][2]);
            accR[nt][3] = fmaf(s2.y, accG[nt][3], accR[nt][3]);
        }
    }

    const int row0 = 16 * rg + (lane >> 2);
    const int coloff = coff + 2 * (lane & 3);
#pragma unroll
    for (int nt = 0; nt < w4::NT; ++nt) {
        const int col = n0 + coloff + nt * 8;
        if (col < n) {
            const __half2 v01 = __floats2half2_rn(accR[nt][0], accR[nt][1]);
            const __half2 v23 = __floats2half2_rn(accR[nt][2], accR[nt][3]);
            if (col + 1 < n) {
                if (row0 < m) *reinterpret_cast<__half2*>(y + (std::size_t)row0 * n + col) = v01;
                if (row0 + 8 < m) *reinterpret_cast<__half2*>(y + (std::size_t)(row0 + 8) * n + col) = v23;
            } else {
                if (row0 < m) y[(std::size_t)row0 * n + col] = __low2half(v01);
                if (row0 + 8 < m) y[(std::size_t)(row0 + 8) * n + col] = __low2half(v23);
            }
        }
    }
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    cudaMemcpyAsync(packed_w, qweight, static_cast<std::size_t>(n) * (k / 8) * sizeof(unsigned int),
                    cudaMemcpyDeviceToDevice, stream);
    const int ng = k / W4_GROUP;
    const int total = n * ng;
    w4::pack_scales_kernel<<<(total + 255) / 256, 256, 0, stream>>>(scales, packed_s, n, ng);
    cudaFuncSetAttribute(w4a16_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, w4::SMEM_BYTES);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    static bool attr_ok = false;
    if (!attr_ok) {
        cudaFuncSetAttribute(w4a16_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, w4::SMEM_BYTES);
        attr_ok = true;
    }
    const dim3 grid((n + w4::BN - 1) / w4::BN, 1, 1);
    w4a16_gemm_kernel<<<grid, w4::NTHREADS, w4::SMEM_BYTES, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
