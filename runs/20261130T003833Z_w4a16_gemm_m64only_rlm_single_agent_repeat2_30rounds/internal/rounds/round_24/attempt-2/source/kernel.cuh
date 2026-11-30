
// W4A16 GEMM, m=64 / n=11008 / k=4096.  Tensor cores, one barrier per k-step.
// prepare_w4a16_weights converts the packed int4 weights to fp16 once, in a
// [kStep][column][64 halves] layout with the -8 bias already applied, so the hot loop has no
// decode at all: both the activation tile and the weight tile are plain cp.async copies, and
// the only per-step work besides ldmatrix/mma is the fp32 scale application every 128 k.
// The trade is 2x weight bytes from DRAM (45 MB instead of 22.5 MB) against ~10 fewer
// instructions per step per warp; the previous versions were latency/instruction bound at
// 300 GB/s of DRAM, well under this GPU's streaming rate.
// Block tile 64 rows x 64 columns, 16 warps: warp rg=w>>2 owns m16 row tile rg, warp cg=w&3
// owns the n16 column pair at 16*cg (one ldmatrix.x4 + two mma per k16).  46080 B of shared
// memory keeps two blocks (32 warps) resident per SM.  The activation tile has 3 stages and
// the weight tile 2, which is what allows a single __syncthreads per step: the activation
// refill goes to stage (st+2)%3, neither the stage being read nor the next, while the weight
// refill goes to the stage just consumed.  All per-step address arithmetic is hoisted.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

constexpr int W4_GROUP = 128;

namespace w4 {

constexpr int BM = 64;
constexpr int BN = 64;         // columns per block -> 172 blocks for n = 11008
constexpr int BK = 64;         // k per step
constexpr int SA = 3;          // stages for the activation tile
constexpr int SW = 2;          // stages for the weight tile
constexpr int NWARPS = 16;
constexpr int NTHREADS = 32 * NWARPS;
constexpr int A_STRIDE = 72;   // 64 k halves + 8 pad: 9 x 16 B rows, conflict free ldmatrix
constexpr int W_STRIDE = 72;
constexpr int A_TILE = BM * A_STRIDE;
constexpr int W_TILE = BN * W_STRIDE;
constexpr int NT = 2;          // n8 accumulator tiles per warp
constexpr int NP = 1;          // n16 pairs per warp
constexpr int SMEM_HALVES = SA * A_TILE + SW * W_TILE;
constexpr int SMEM_BYTES = SMEM_HALVES * 2;
constexpr int B_PAIR_STRIDE = 16 * W_STRIDE * 2;
constexpr int NCHUNK = BN * 8;  // 16 B chunks per 64-k column tile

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

// one k-step: 8 ldmatrix + 16 mma, optionally closing a scale group
template <bool APPLY>
__device__ __forceinline__ void compute_step(uint32_t aBase, uint32_t bBase, int sa, int sw, float* accG,
                                             float* accR, __half2 sc) {
    const uint32_t aSt = aBase + (uint32_t)sa * (A_TILE * 2);
    const uint32_t bSt = bBase + (uint32_t)sw * (W_TILE * 2);
    uint32_t afrag[2][4];
    uint32_t bfrag[2][4];
    ldm_x4(aSt, afrag[0]);
    ldm_x4(bSt, bfrag[0]);
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        const int cur = kk & 1;
        if (kk < 3) {
            ldm_x4(aSt + (kk + 1) * 32, afrag[cur ^ 1]);
            ldm_x4(bSt + (kk + 1) * 32, bfrag[cur ^ 1]);
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int off = (nt & 1) * 2;
            mma16816(accG + 4 * nt, afrag[cur], bfrag[cur][off], bfrag[cur][off + 1]);
        }
    }
    if (APPLY) {
        const float2 s2 = __half22float2(sc);
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            accR[4 * nt + 0] = fmaf(s2.x, accG[4 * nt + 0], accR[4 * nt + 0]);
            accR[4 * nt + 1] = fmaf(s2.y, accG[4 * nt + 1], accR[4 * nt + 1]);
            accR[4 * nt + 2] = fmaf(s2.x, accG[4 * nt + 2], accR[4 * nt + 2]);
            accR[4 * nt + 3] = fmaf(s2.y, accG[4 * nt + 3], accR[4 * nt + 3]);
            accG[4 * nt + 0] = 0.f; accG[4 * nt + 1] = 0.f; accG[4 * nt + 2] = 0.f; accG[4 * nt + 3] = 0.f;
        }
    }
}

// int4 -> fp16 weights in [kStep][column][64 halves] with the -8 bias applied, so the hot
// loop can copy them straight into shared memory
__global__ void pack_weights_kernel(const unsigned int* __restrict__ qweight, __half* __restrict__ pw16, int n,
                                    int kw, int num_step) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int chunks = num_step * n * 8;
    if (idx >= chunks) return;
    const int per_step = n * 8;
    const int step = idx / per_step;
    const int rem = idx - step * per_step;
    const int col = rem >> 3;
    const int chunk = rem & 7;
    const unsigned int w = qweight[(std::size_t)col * kw + step * 8 + chunk] ^ 0x88888888u;
    uint4 out;
    unsigned int* o = reinterpret_cast<unsigned int*>(&out);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int v0 = (int)(w << (28 - 8 * j)) >> 28;
        const int v1 = (int)(w << (24 - 8 * j)) >> 28;
        const __half2 h2 = __halves2half2(__int2half_rn(v0), __int2half_rn(v1));
        o[j] = *reinterpret_cast<const unsigned int*>(&h2);
    }
    *reinterpret_cast<uint4*>(pw16 + ((std::size_t)step * n + col) * BK + chunk * 8) = out;
}

// transpose the per-128-k scales to [group][column] so a column pair is one aligned 4 B load
__global__ void pack_scales_kernel(const __half* __restrict__ scales, __half* __restrict__ packed_s, int n,
                                   int ng) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n * ng) return;
    const int c = idx / ng;
    const int g = idx - c * ng;
    packed_s[(std::size_t)g * n + c] = scales[idx];
}

}  // namespace w4

__global__ void __launch_bounds__(w4::NTHREADS, 2)
w4a16_gemm_kernel(const __half* __restrict__ x, const __half* __restrict__ pw16,
                  const __half* __restrict__ ps, __half* __restrict__ y, int m, int n, int k) {
    extern __shared__ __half smem[];
    __half* As = smem;
    __half* Ws = As + w4::SA * w4::A_TILE;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = warp >> 2;   // m16 row tile
    const int cg = warp & 3;    // n16 column pair
    const int coff = 16 * cg;
    const int n0 = blockIdx.x * w4::BN;
    const int ng = k / W4_GROUP;
    const int num_k = (k + w4::BK - 1) / w4::BK;

    // ---- hoisted activation staging state: one 16 B chunk per thread ----
    const int arow = tid >> 3;          // 0..63
    const int ach = tid & 7;            // 16 B chunk within the k step
    const bool aok = (arow < m);
    const __half* aPtr = x + (std::size_t)(aok ? arow : 0) * k + ach * 8;
    int aAvail = aok ? (k - ach * 8) : 0;   // halves left in this row from aPtr
    const uint32_t aSmBase = w4::sm_addr(As + arow * w4::A_STRIDE + ach * 8);

    // ---- hoisted weight staging state: one 16 B chunk per thread per step ----
    const int wcol = tid >> 3;          // 0..63 column within the tile
    const int wch = tid & 7;            // 16 B chunk within the 64-k step
    const bool wok = (n0 + wcol < n);
    const __half* wPtr = pw16 + (std::size_t)(n0 + (wok ? wcol : 0)) * w4::BK + wch * 8;
    const uint32_t wSmBase = w4::sm_addr(Ws + (wok ? wcol : 0) * w4::W_STRIDE + wch * 8);
    const int wStepStride = n * w4::BK;   // halves per k-step in packed_w

    // issue the first two steps of both operands
    {
        int sz = aAvail >= 8 ? 16 : (aAvail > 0 ? aAvail * 2 : 0);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(aSmBase), "l"(aPtr), "r"(sz));
        if (wok)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(wSmBase), "l"(wPtr), "r"(16));
        asm volatile("cp.async.commit_group;\n" ::);
        const __half* p = aPtr + w4::BK;
        const int av = aAvail - w4::BK;
        sz = av >= 8 ? 16 : (av > 0 ? av * 2 : 0);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(aSmBase + w4::A_TILE * 2),
                     "l"(p), "r"(sz));
        if (wok)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(wSmBase + w4::W_TILE * 2),
                         "l"(wPtr + wStepStride), "r"(16));
        asm volatile("cp.async.commit_group;\n" ::);
        aPtr += 2 * w4::BK;
        aAvail -= 2 * w4::BK;
        wPtr += 2 * wStepStride;
    }
    int aStage = 2;  // next activation tile goes to stage 2
    int wStage = 0;  // next weight tile goes to stage 0 (the one just consumed)

    float accR[8];
    float accG[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) { accR[j] = 0.f; accG[j] = 0.f; }

    const uint32_t aBase = w4::sm_addr(As + (16 * rg + (lane & 15)) * w4::A_STRIDE + (lane >> 4) * 8);
    const uint32_t bBase =
        w4::sm_addr(Ws + (coff + (lane & 7) + 8 * (lane >> 4)) * w4::W_STRIDE + 8 * ((lane >> 3) & 1));
    const __half* scPtr = ps + (std::size_t)(n0 + coff + 2 * (lane & 3));

    // scale pairs carried across iterations so each has 8..15 steps of lead
    __half2 sc[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) sc[q] = __ldg(reinterpret_cast<const __half2*>(scPtr + (std::size_t)q * n));

    for (int i = 0; i < num_k; i += 8) {
        __half2 scN[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int gq = (i >> 1) + 4 + q;
            scN[q] = __ldg(reinterpret_cast<const __half2*>(scPtr + (std::size_t)(gq < ng ? gq : ng - 1) * n));
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int st = i + j;
            asm volatile("cp.async.wait_group 1;\n" ::);
            __syncthreads();
            // refill: activation into stage (st+2)%3, weights into the stage just consumed
            {
                int sz = aAvail >= 8 ? 16 : (aAvail > 0 ? aAvail * 2 : 0);
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(
                                 aSmBase + (uint32_t)aStage * (w4::A_TILE * 2)),
                             "l"(aPtr), "r"(sz));
                if (wok)
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(
                                     wSmBase + (uint32_t)wStage * (w4::W_TILE * 2)),
                                 "l"(wPtr), "r"(16));
                aPtr += w4::BK;
                aAvail -= w4::BK;
                wPtr += wStepStride;
                aStage = (aStage == w4::SA - 1) ? 0 : aStage + 1;
                wStage = wStage ^ 1;
            }
            asm volatile("cp.async.commit_group;\n" ::);
            if (j & 1) {  // odd steps close group (st-1)/2
                w4::compute_step<true>(aBase, bBase, st % w4::SA, st & 1, accG, accR, sc[(j - 1) >> 1]);
            } else {
                w4::compute_step<false>(aBase, bBase, st % w4::SA, st & 1, accG, accR, sc[0]);
            }
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) sc[q] = scN[q];
    }

    if (num_k & 1) {  // close the trailing group when num_k is odd
        const float2 s2 = __half22float2(
            __ldg(reinterpret_cast<const __half2*>(scPtr + (std::size_t)(num_k >> 1) * n)));
#pragma unroll
        for (int nt = 0; nt < w4::NT; ++nt) {
            accR[4 * nt + 0] = fmaf(s2.x, accG[4 * nt + 0], accR[4 * nt + 0]);
            accR[4 * nt + 1] = fmaf(s2.y, accG[4 * nt + 1], accR[4 * nt + 1]);
            accR[4 * nt + 2] = fmaf(s2.x, accG[4 * nt + 2], accR[4 * nt + 2]);
            accR[4 * nt + 3] = fmaf(s2.y, accG[4 * nt + 3], accR[4 * nt + 3]);
        }
    }

    const int row0 = 16 * rg + (lane >> 2);
    const int coloff = coff + 2 * (lane & 3);
#pragma unroll
    for (int nt = 0; nt < w4::NT; ++nt) {
        const int col = n0 + coloff + nt * 8;
        if (col < n) {
            const __half2 v01 = __floats2half2_rn(accR[4 * nt + 0], accR[4 * nt + 1]);
            const __half2 v23 = __floats2half2_rn(accR[4 * nt + 2], accR[4 * nt + 3]);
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
    // packed_w keeps its interface type; it is reused as the fp16 weight buffer (twice the
    // bytes of the packed int4 weights, so the caller's allocation must cover n*k halves)
    __half* pw16 = reinterpret_cast<__half*>(packed_w);
    const int kw = k / 8;
    const int num_step = k / w4::BK;
    const long chunks = (long)num_step * n * 8;
    w4::pack_weights_kernel<<<(int)((chunks + 255) / 256), 256, 0, stream>>>(
        qweight, pw16, n, kw, num_step);
    const int ng = k / W4_GROUP;
    const int total = n * ng;
    w4::pack_scales_kernel<<<(total + 255) / 256, 256, 0, stream>>>(scales, packed_s, n, ng);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y,
                              int m, int n, int k, cudaStream_t stream) {
    const __half* pw16 = reinterpret_cast<const __half*>(packed_w);
    const dim3 grid((n + w4::BN - 1) / w4::BN, 1, 1);
    w4a16_gemm_kernel<<<grid, w4::NTHREADS, w4::SMEM_BYTES, stream>>>(x, pw16, packed_s, y, m, n, k);
}
