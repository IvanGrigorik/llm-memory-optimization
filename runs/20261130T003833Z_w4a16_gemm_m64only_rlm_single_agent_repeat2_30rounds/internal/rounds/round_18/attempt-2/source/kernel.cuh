
// W4A16 GEMM, m=64 / n=11008 / k=4096.  Tensor cores.
// One block per 64 columns (172 blocks for n = 11008) with 1024 threads = 32 warps, so a
// single resident block already fills the SM (ncu reported only 0.61 full waves for the
// 16-warp / 2-block layout, i.e. most SMs ran one block = 16 warps).  Warp rg=w>>3 owns
// m16 row tile rg and warp cg=w&7 owns the n8 column tile at 8*cg.
// Shared memory 64512 B (one block per SM): 4 stages for the activation tile and 3 for the
// decoded weight tile.  The refill targets stage (st+2)%SA resp. (st+2)%SW, which is
// neither the stage being consumed nor the next one, so one __syncthreads per k-step
// suffices and the refill does not sit on the barrier's critical path.
// Packed weight words live in eight compile-time indexed register slots prefetched eight
// k-steps ahead; the scale pair of each 128-wide group is prefetched into registers.
// Nibbles become fp16 integers with one XOR per word (nibble-8 == sign extension of
// nibble^8); the fp16 group scale is applied in fp32 between groups.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

constexpr int W4_GROUP = 128;

namespace w4 {

constexpr int BM = 64;
constexpr int BN = 64;         // columns per block
constexpr int BK = 64;         // k per step
constexpr int SA = 4;          // stages for the activation tile
constexpr int SW = 3;          // stages for the decoded weight tile
constexpr int NWARPS = 32;
constexpr int NTHREADS = 32 * NWARPS;
constexpr int A_STRIDE = 72;   // 64 k halves + 8 pad: 9 x 16 B rows, conflict free ldmatrix
constexpr int W_STRIDE = 72;
constexpr int A_TILE = BM * A_STRIDE;
constexpr int W_TILE = BN * W_STRIDE;
constexpr int SMEM_HALVES = SA * A_TILE + SW * W_TILE;
constexpr int SMEM_BYTES = SMEM_HALVES * 2;
constexpr int NSLOT = 8;
constexpr int NLOAD = BN * 8;  // threads that take part in the weight decode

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

__device__ __forceinline__ void ldm_x2(uint32_t addr, uint32_t* d) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(d[0]), "=r"(d[1])
                 : "r"(addr));
}

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// one k-step: 8 ldmatrix + 4 mma, optionally closing a scale group
template <bool APPLY>
__device__ __forceinline__ void compute_step(uint32_t aBase, uint32_t bBase, int sa, int sw, float* accG,
                                             float* accR, __half2 sc) {
    const uint32_t aSt = aBase + (uint32_t)sa * (A_TILE * 2);
    const uint32_t bSt = bBase + (uint32_t)sw * (W_TILE * 2);
    uint32_t afrag[2][4];
    uint32_t bfrag[2][2];
    ldm_x4(aSt, afrag[0]);
    ldm_x2(bSt, bfrag[0]);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        const int cur = kk & 1;
        if (kk < 3) {
            ldm_x4(aSt + (kk + 1) * 32, afrag[cur ^ 1]);
            ldm_x2(bSt + (kk + 1) * 32, bfrag[cur ^ 1]);
        }
        mma16816(accG, afrag[cur], bfrag[cur][0], bfrag[cur][1]);
    }
    if (APPLY) {
        const float2 s2 = __half22float2(sc);
        accR[0] = fmaf(s2.x, accG[0], accR[0]);
        accR[1] = fmaf(s2.y, accG[1], accR[1]);
        accR[2] = fmaf(s2.x, accG[2], accR[2]);
        accR[3] = fmaf(s2.y, accG[3], accR[3]);
        accG[0] = 0.f; accG[1] = 0.f; accG[2] = 0.f; accG[3] = 0.f;
    }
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
    const int rg = warp >> 3;   // m16 row tile
    const int cg = warp & 7;    // n8 column tile
    const int coff = 8 * cg;
    const int n0 = blockIdx.x * w4::BN;
    const int ng = k / W4_GROUP;
    const int kw = k / 8;
    const int num_k = (k + w4::BK - 1) / w4::BK;
    const bool act = (tid < w4::NLOAD);  // half the threads stage A and decode W

    // ---- hoisted activation staging state: one 16 B chunk per active thread ----
    const int arow = tid >> 3;          // 0..63
    const int ach = tid & 7;            // 16 B chunk within the k step
    const bool aok = act && (arow < m);
    const __half* aPtr = x + (std::size_t)(aok ? arow : 0) * k + ach * 8;
    const int aAvail = aok ? (k - ach * 8) : 0;
    const uint32_t aSmBase = w4::sm_addr(As + (act ? arow : 0) * w4::A_STRIDE + ach * 8);

    // ---- hoisted weight prefetch state ----
    const int wrow = tid >> 3;          // column within the 64-column tile
    const int wo = tid & 7;             // word within the 8-word k step
    const bool wok = act && (n0 + wrow < n);
    const unsigned int* wPtr = pw + (std::size_t)(n0 + (act ? wrow : 0)) * kw + wo;

    unsigned int slot[w4::NSLOT];
#pragma unroll
    for (int j = 0; j < w4::NSLOT; ++j) slot[j] = (wok && j < num_k) ? wPtr[j * 8] : 0u;
    wPtr += w4::NSLOT * 8;

    // decode step 0 into stage 0
    if (act) {
        const unsigned int w = slot[0] ^ 0x88888888u;  // nibble^8 sign-extends to nibble-8
        uint4 out;
        unsigned int* o = reinterpret_cast<unsigned int*>(&out);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int v0 = (int)(w << (28 - 8 * j)) >> 28;
            const int v1 = (int)(w << (24 - 8 * j)) >> 28;
            const __half2 h2 = __halves2half2(__int2half_rn(v0), __int2half_rn(v1));
            o[j] = *reinterpret_cast<const unsigned int*>(&h2);
        }
        *reinterpret_cast<uint4*>(Ws + wrow * w4::W_STRIDE + wo * 8) = out;
        slot[0] = (wok && w4::NSLOT < num_k) ? wPtr[0] : 0u;
        wPtr += 8;
    }

    // issue the first two activation tiles
    {
        int sz = aAvail >= 8 ? 16 : (aAvail > 0 ? aAvail * 2 : 0);
        if (act)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(aSmBase), "l"(aPtr), "r"(sz));
        asm volatile("cp.async.commit_group;\n" ::);
        const __half* p = aPtr + w4::BK;
        const int av = aAvail - w4::BK;
        sz = av >= 8 ? 16 : (av > 0 ? av * 2 : 0);
        if (act)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(aSmBase + w4::A_TILE * 2),
                         "l"(p), "r"(sz));
        asm volatile("cp.async.commit_group;\n" ::);
        aPtr += 2 * w4::BK;
    }
    int aStage = 2;  // next activation tile goes to stage 2

    float accR[4];
    float accG[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { accR[j] = 0.f; accG[j] = 0.f; }

    const uint32_t aBase = w4::sm_addr(As + (16 * rg + (lane & 15)) * w4::A_STRIDE + (lane >> 4) * 8);
    const uint32_t bBase = w4::sm_addr(Ws + (coff + (lane & 7)) * w4::W_STRIDE + 8 * ((lane >> 3) & 1));
    const __half* scPtr = ps + (std::size_t)n0 + coff + 2 * (lane & 3);

    int i = 0;
    for (; i + w4::NSLOT <= num_k; i += w4::NSLOT) {
        // the four 128-wide groups this unrolled block touches
        __half2 sc[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
            sc[q] = __ldg(reinterpret_cast<const __half2*>(scPtr + (std::size_t)((i >> 1) + q) * n));
#pragma unroll
        for (int j = 0; j < w4::NSLOT; ++j) {
            const int st = i + j;
            const int jn = (j + 1) & 7;
            asm volatile("cp.async.wait_group 1;\n" ::);
            __syncthreads();
            // activation tile for step st+2
            if (act) {
                int sz = aAvail >= 8 ? 16 : (aAvail > 0 ? aAvail * 2 : 0);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(
                                 aSmBase + (uint32_t)aStage * (w4::A_TILE * 2)),
                             "l"(aPtr), "r"(sz));
            }
            aPtr += w4::BK;
            aStage = (aStage == w4::SA - 1) ? 0 : aStage + 1;
            // decoded weights for step st+1, then refill that slot for step st+9
            if (act && st + 1 < num_k) {
                const unsigned int w = slot[jn] ^ 0x88888888u;
                uint4 out;
                unsigned int* o = reinterpret_cast<unsigned int*>(&out);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int v0 = (int)(w << (28 - 8 * q)) >> 28;
                    const int v1 = (int)(w << (24 - 8 * q)) >> 28;
                    const __half2 h2 = __halves2half2(__int2half_rn(v0), __int2half_rn(v1));
                    o[q] = *reinterpret_cast<const unsigned int*>(&h2);
                }
                const int wstage = (st + 2) % w4::SW;
                *reinterpret_cast<uint4*>(Ws + wstage * w4::W_TILE + wrow * w4::W_STRIDE + wo * 8) = out;
                if (st + 9 < num_k) {
                    slot[jn] = wok ? wPtr[0] : 0u;
                    wPtr += 8;
                }
            }
            asm volatile("cp.async.commit_group;\n" ::);

            if (j & 1) {  // odd steps close group (st-1)/2
                w4::compute_step<true>(aBase, bBase, st % w4::SA, st % w4::SW, accG, accR, sc[(j - 1) >> 1]);
            } else {
                w4::compute_step<false>(aBase, bBase, st % w4::SA, st % w4::SW, accG, accR, sc[0]);
            }
        }
    }
    // tail (never taken for k = 4096)
    for (; i < num_k; ++i) {
        const __half2 scT = __ldg(reinterpret_cast<const __half2*>(scPtr + (std::size_t)(i >> 1) * n));
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
        if (act) {
            int sz = aAvail >= 8 ? 16 : (aAvail > 0 ? aAvail * 2 : 0);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(
                             aSmBase + (uint32_t)aStage * (w4::A_TILE * 2)),
                         "l"(aPtr), "r"(sz));
        }
        aPtr += w4::BK;
        aStage = (aStage == w4::SA - 1) ? 0 : aStage + 1;
        if (act && i + 1 < num_k) {
            const unsigned int w = (wok ? wPtr[0] : 0u) ^ 0x88888888u;
            wPtr += 8;
            uint4 out;
            unsigned int* o = reinterpret_cast<unsigned int*>(&out);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int v0 = (int)(w << (28 - 8 * q)) >> 28;
                const int v1 = (int)(w << (24 - 8 * q)) >> 28;
                const __half2 h2 = __halves2half2(__int2half_rn(v0), __int2half_rn(v1));
                o[q] = *reinterpret_cast<const unsigned int*>(&h2);
            }
            *reinterpret_cast<uint4*>(Ws + ((i + 2) % w4::SW) * w4::W_TILE + wrow * w4::W_STRIDE + wo * 8) = out;
        }
        asm volatile("cp.async.commit_group;\n" ::);
        if (i & 1) {
            w4::compute_step<true>(aBase, bBase, i % w4::SA, i % w4::SW, accG, accR, scT);
        } else {
            w4::compute_step<false>(aBase, bBase, i % w4::SA, i % w4::SW, accG, accR, scT);
        }
    }

    if (num_k & 1) {  // close the trailing group when num_k is odd
        const float2 s2 =
            __half22float2(__ldg(reinterpret_cast<const __half2*>(scPtr + (std::size_t)(num_k >> 1) * n)));
        accR[0] = fmaf(s2.x, accG[0], accR[0]);
        accR[1] = fmaf(s2.y, accG[1], accR[1]);
        accR[2] = fmaf(s2.x, accG[2], accR[2]);
        accR[3] = fmaf(s2.y, accG[3], accR[3]);
    }

    const int row0 = 16 * rg + (lane >> 2);
    const int col = n0 + coff + 2 * (lane & 3);
    if (col < n) {
        const __half2 v01 = __floats2half2_rn(accR[0], accR[1]);
        const __half2 v23 = __floats2half2_rn(accR[2], accR[3]);
        if (col + 1 < n) {
            if (row0 < m) *reinterpret_cast<__half2*>(y + (std::size_t)row0 * n + col) = v01;
            if (row0 + 8 < m) *reinterpret_cast<__half2*>(y + (std::size_t)(row0 + 8) * n + col) = v23;
        } else {
            if (row0 < m) y[(std::size_t)row0 * n + col] = __low2half(v01);
            if (row0 + 8 < m) y[(std::size_t)(row0 + 8) * n + col] = __low2half(v23);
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
    // the main kernel needs more than the default 48 KB of dynamic shared memory
    cudaFuncSetAttribute(w4a16_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, w4::SMEM_BYTES);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    static bool attr_ok = false;
    if (!attr_ok) {  // also set here in case prepare was not called first
        cudaFuncSetAttribute(w4a16_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, w4::SMEM_BYTES);
        attr_ok = true;
    }
    const dim3 grid((n + w4::BN - 1) / w4::BN, 1, 1);
    w4a16_gemm_kernel<<<grid, w4::NTHREADS, w4::SMEM_BYTES, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
