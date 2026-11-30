
// W4A16 GEMM, m=64 / n=11008 / k=4096.  Tensor cores.
// Block tile 64 rows x 64 columns, 8 warps: warp (rg=w>>1, cg=w&1) owns m16 tile rg and the
// 32 columns 32*cg..32*cg+31 (two n16 pairs).
// Shared memory 50176 B per block, so two blocks (16 warps) are resident per SM.
// The A (activation) tile has THREE stages but the decoded weight tile only two, which is
// what lets the loop run with a single __syncthreads per k-step: the A refill targets
// stage (i+2)%3, which is neither the stage being consumed nor the next one, and the weight
// decode targets the stage the next step reads (safe behind the single barrier).
// Weight words live in by-value structs (a runtime-indexed local array spilled to local
// memory in an earlier version); nibbles become fp16 integers with one XOR per word
// (nibble-8 == sign extension of nibble^8) and each 128-wide k group's fp16 scale is
// applied in fp32 between groups.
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
constexpr int SW = 2;          // stages for the decoded weight tile
constexpr int NWARPS = 16;
constexpr int NTHREADS = 32 * NWARPS;
constexpr int A_STRIDE = 72;   // 64 k halves + 8 pad: 9 x 16 B rows, conflict free ldmatrix
constexpr int W_STRIDE = 72;
constexpr int A_TILE = BM * A_STRIDE;
constexpr int W_TILE = BN * W_STRIDE;
constexpr int NT = 2;          // n8 accumulator tiles per warp
constexpr int NP = 1;          // n16 pairs per warp
constexpr int WCOL = BN / 64;  // packed weight words per thread (one per 64 columns)
constexpr int SMEM_HALVES = SA * A_TILE + SW * W_TILE;
constexpr int SMEM_BYTES = SMEM_HALVES * 2;
constexpr int B_PAIR_STRIDE = 16 * W_STRIDE * 2;

// weight words held by value so they stay in registers
struct WW {
    unsigned int w[WCOL];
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

__device__ __forceinline__ void issue_a(__half* dst, const __half* __restrict__ x, int m, int k, int step,
                                        int tid) {
    const int row0 = tid >> 3;
    const int ch = tid & 7;
    const int koff = step * BK + ch * 8;
    const bool kok = (koff < k);
    const int rem = kok ? (k - koff) : 0;
    const int nb = (rem >= 8 ? 8 : rem) * 2;
    const int kc = kok ? koff : 0;
#pragma unroll
    for (int c = 0; c < BM * 8 / NTHREADS; ++c) {
        const int row = row0 + (NTHREADS / 8) * c;
        const uint32_t d = sm_addr(dst + row * A_STRIDE + ch * 8);
        const __half* s = x + (std::size_t)(row < m ? row : 0) * k + kc;
        const int sz = (row < m) ? nb : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(s), "r"(sz));
    }
}

__device__ __forceinline__ WW load_w(const unsigned int* __restrict__ pw, int n0, int n, int kw, int step,
                                     int tid) {
    WW r;
    const int row0 = tid >> 3;
    const int wo = tid & 7;
    const int base = step * (BK / 8) + wo;
    const bool wok = (base < kw);
#pragma unroll
    for (int c = 0; c < WCOL; ++c) {
        const int col = n0 + row0 + 64 * c;
        r.w[c] = (wok && col < n) ? pw[(std::size_t)col * kw + base] : 0u;
    }
    return r;
}

__device__ __forceinline__ void decode_w(__half* dst, int tid, WW src) {
    const int row0 = tid >> 3;
    const int wo = tid & 7;
#pragma unroll
    for (int c = 0; c < WCOL; ++c) {
        const int row = row0 + 64 * c;
        const unsigned int w = src.w[c] ^ 0x88888888u;  // nibble^8 sign-extends to nibble-8
        uint4 out;
        unsigned int* o = reinterpret_cast<unsigned int*>(&out);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int v0 = (int)(w << (28 - 8 * j)) >> 28;
            const int v1 = (int)(w << (24 - 8 * j)) >> 28;
            const __half2 h2 = __halves2half2(__int2half_rn(v0), __int2half_rn(v1));
            o[j] = *reinterpret_cast<const unsigned int*>(&h2);
        }
        *reinterpret_cast<uint4*>(dst + row * W_STRIDE + wo * 8) = out;
    }
}

// the scale pairs this warp needs for one 128-wide k group, held in registers
struct SC {
    __half2 h[NT];
};

__device__ __forceinline__ SC load_scales(const __half* __restrict__ ps, int n, int n0, int coff, int lane,
                                          int g) {
    SC r;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int col = n0 + coff + nt * 8 + 2 * (lane & 3);
        r.h[nt] = __ldg(reinterpret_cast<const __half2*>(ps + (std::size_t)g * n + col));
    }
    return r;
}

// one k-step: 12 x ldmatrix + 16 mma, then optionally close a scale group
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
            // packed_s is group-major, so the two neighbouring columns of an n8 tile are one
            // aligned 4 B load (col is always even and n is even)
            const float2 s2 = __half22float2(sc.h[nt]);
            accR[nt][0] = fmaf(s2.x, accG[nt][0], accR[nt][0]);
            accR[nt][1] = fmaf(s2.y, accG[nt][1], accR[nt][1]);
            accR[nt][2] = fmaf(s2.x, accG[nt][2], accR[nt][2]);
            accR[nt][3] = fmaf(s2.y, accG[nt][3], accR[nt][3]);
            accG[nt][0] = 0.f; accG[nt][1] = 0.f; accG[nt][2] = 0.f; accG[nt][3] = 0.f;
        }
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

__global__ void __launch_bounds__(w4::NTHREADS, 2)
w4a16_gemm_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ pw,
                  const __half* __restrict__ ps, __half* __restrict__ y, int m, int n, int k) {
    extern __shared__ __half smem[];
    __half* As = smem;
    __half* Ws = As + w4::SA * w4::A_TILE;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = warp >> 2;   // m16 row tile
    const int cg = warp & 3;    // 16-column pair
    const int coff = 16 * cg;
    const int n0 = blockIdx.x * w4::BN;
    const int ng = k / W4_GROUP;
    const int kw = k / 8;
    const int num_k = (k + w4::BK - 1) / w4::BK;

    // eight register slots hold the packed weight words of the next eight k-steps, so the
    // loads stay in flight for eight steps (~14 us) and DRAM sees enough requests to
    // saturate (the previous two-step distance left only ~1.3 KB in flight per SM).
    w4::WW slot[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) slot[j] = w4::load_w(pw, n0, n, kw, j, tid);
    w4::decode_w(Ws, tid, slot[0]);  // weights of step 0
    slot[0] = w4::load_w(pw, n0, n, kw, 8, tid);  // ...and refill it for step 8
    if (0 < num_k) w4::issue_a(As, x, m, k, 0, tid);
    asm volatile("cp.async.commit_group;\n" ::);
    if (1 < num_k) w4::issue_a(As + w4::A_TILE, x, m, k, 1, tid);
    asm volatile("cp.async.commit_group;\n" ::);

    float accR[w4::NT][4];
    float accG[w4::NT][4];
#pragma unroll
    for (int i = 0; i < w4::NT; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) { accR[i][j] = 0.f; accG[i][j] = 0.f; }

    const uint32_t aBase = w4::sm_addr(As + (16 * rg + (lane & 15)) * w4::A_STRIDE + (lane >> 4) * 8);
    const uint32_t bBase = w4::sm_addr(Ws + (coff + (lane & 7) + 8 * (lane >> 4)) * w4::W_STRIDE +
                                       8 * ((lane >> 3) & 1));

    // main loop, unrolled by 8 so every weight-slot index is a compile-time constant
    int i = 0;
    for (; i + 8 <= num_k; i += 8) {
#pragma unroll
        w4::SC scPair = w4::load_scales(ps, n, n0, coff, lane, i >> 1);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int st = i + j;               // this step
            const int jn = (j + 1) & 7;         // slot of the next step
            if ((j & 1) == 0 && j > 0) scPair = w4::load_scales(ps, n, n0, coff, lane, st >> 1);
            asm volatile("cp.async.wait_group 1;\n" ::);
            __syncthreads();                    // single barrier per step
            if (st + 2 < num_k) w4::issue_a(As + ((st + 2) % w4::SA) * w4::A_TILE, x, m, k, st + 2, tid);
            if (st + 1 < num_k) {
                w4::decode_w(Ws + ((st + 1) & 1) * w4::W_TILE, tid, slot[jn]);
                if (st + 9 < num_k) slot[jn] = w4::load_w(pw, n0, n, kw, st + 9, tid);
            }
            asm volatile("cp.async.commit_group;\n" ::);
            if (j & 1) {
                w4::compute_step<true>(aBase, bBase, st % w4::SA, st & 1, coff, accG, accR, scPair, lane);
            } else {
                w4::compute_step<false>(aBase, bBase, st % w4::SA, st & 1, coff, accG, accR, scPair, lane);
            }
        }
    }
    // tail (never taken for k = 4096): unpipelined but identical arithmetic
    for (; i < num_k; ++i) {
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();
        if (i + 2 < num_k) w4::issue_a(As + ((i + 2) % w4::SA) * w4::A_TILE, x, m, k, i + 2, tid);
        if (i + 1 < num_k) {
            w4::WW t = w4::load_w(pw, n0, n, kw, i + 1, tid);
            w4::decode_w(Ws + ((i + 1) & 1) * w4::W_TILE, tid, t);
        }
        asm volatile("cp.async.commit_group;\n" ::);
        const w4::SC scT = w4::load_scales(ps, n, n0, coff, lane, i >> 1);
        if (i & 1) {
            w4::compute_step<true>(aBase, bBase, i % w4::SA, i & 1, coff, accG, accR, scT, lane);
        } else {
            w4::compute_step<false>(aBase, bBase, i % w4::SA, i & 1, coff, accG, accR, scT, lane);
        }
    }

    if (num_k & 1) {  // close the trailing scale group when num_k is odd
#pragma unroll
        for (int nt = 0; nt < w4::NT; ++nt) {
            const int col = n0 + coff + nt * 8 + 2 * (lane & 3);
            const int g = num_k >> 1;
            const float2 s2 = __half22float2(
                __ldg(reinterpret_cast<const __half2*>(ps + (std::size_t)g * n + col)));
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
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + w4::BN - 1) / w4::BN, 1, 1);
    w4a16_gemm_kernel<<<grid, w4::NTHREADS, w4::SMEM_BYTES, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
