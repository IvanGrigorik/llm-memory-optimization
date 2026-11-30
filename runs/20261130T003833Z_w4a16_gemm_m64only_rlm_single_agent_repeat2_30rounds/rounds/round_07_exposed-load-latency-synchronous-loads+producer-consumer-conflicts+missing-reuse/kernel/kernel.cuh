
// W4A16 GEMM, m=64 / n=11008 / k=4096.  Tensor cores, 3-stage cp.async pipeline.
// BN=40 gives 276 blocks, so two blocks (8 warps) are resident per SM instead of one
// (the 138-block / BN=80 variant was capped at 8.3% occupancy by the grid size).
// One warp owns one m16 row tile and all 40 columns.  Nibbles are decoded to fp16
// integers in shared memory with a single XOR-8 per word (nibble-8 == sign-extend of
// nibble^8), and each 128-wide k group's fp16 scale is applied in fp32.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

constexpr int W4_GROUP = 128;

namespace w4 {

constexpr int BM = 64;
constexpr int BN = 40;         // columns per block -> 276 blocks for n = 11008
constexpr int BK = 64;         // k per stage
constexpr int STAGES = 3;
constexpr int NTHREADS = 128;  // 4 warps
constexpr int A_STRIDE = 72;
constexpr int W_STRIDE = 72;
constexpr int A_TILE = BM * A_STRIDE;
constexpr int W_TILE = BN * W_STRIDE;
constexpr int NTILES = BN / 8;         // 5 n8 tiles
constexpr int NPAIR = (BN + 15) / 16;  // 3 n16 pairs
constexpr int WCOL = (BN + 15) / 16;   // column groups of 16 handled per thread
constexpr int SMEM_HALVES = STAGES * (A_TILE + W_TILE) + 32 * BN;
constexpr int SMEM_BYTES = SMEM_HALVES * 2;
constexpr int B_PAIR_STRIDE = 16 * W_STRIDE * 2;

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
    for (int c = 0; c < 4; ++c) {
        const int row = row0 + 16 * c;
        const uint32_t d = sm_addr(dst + row * A_STRIDE + ch * 8);
        const __half* s = x + (std::size_t)(row < m ? row : 0) * k + kc;
        const int sz = (row < m) ? nb : 0;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(s), "r"(sz));
    }
}

// one packed weight word (8 nibbles = 8 k) for up to 3 columns: rows r, r+16, r+32
__device__ __forceinline__ void load_w(const unsigned int* __restrict__ pw, int n0, int n, int kw, int step,
                                       int tid, unsigned int* dst) {
    const int row0 = tid >> 3;
    const int wo = tid & 7;
    const int base = step * (BK / 8) + wo;
    const bool wok = (base < kw);
#pragma unroll
    for (int c = 0; c < WCOL; ++c) {
        const int col = n0 + row0 + 16 * c;
        dst[c] = (wok && col < n) ? pw[(std::size_t)col * kw + base] : 0u;
    }
}

__device__ __forceinline__ void decode_w(__half* dst, int tid, const unsigned int* src) {
    const int row0 = tid >> 3;
    const int wo = tid & 7;
#pragma unroll
    for (int c = 0; c < WCOL; ++c) {
        const int row = row0 + 16 * c;
        if (row < BN) {
            const unsigned int w = src[c] ^ 0x88888888u;  // nibble^8 sign-extends to nibble-8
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
}

}  // namespace w4

__global__ void __launch_bounds__(w4::NTHREADS, 2)
w4a16_gemm_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ pw,
                  const __half* __restrict__ ps, __half* __restrict__ y, int m, int n, int k) {
    extern __shared__ __half smem[];
    __half* As = smem;
    __half* Ws = As + w4::STAGES * w4::A_TILE;
    __half* Ss = Ws + w4::STAGES * w4::W_TILE;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n0 = blockIdx.x * w4::BN;
    const int ng = k / W4_GROUP;
    const int kw = k / 8;
    const int num_k = (k + w4::BK - 1) / w4::BK;

    // gather the scale tile Ss[g][col] from the [col][g] layout; consecutive lanes take
    // consecutive g, so each warp reads one contiguous 64 B line per column
    for (int idx = tid; idx < w4::BN * ng; idx += w4::NTHREADS) {
        const int col = idx / ng;
        const int g = idx - col * ng;
        const int gc = n0 + col;
        Ss[g * w4::BN + col] = (gc < n) ? ps[(std::size_t)gc * ng + g]
                                        : __ushort_as_half((unsigned short)0);
    }

    // four register slots so each weight load is issued two k-steps before it is decoded
    // (long_scoreboard was the dominant stall with a one-step distance)
    unsigned int wreg[4][w4::WCOL];
    w4::load_w(pw, n0, n, kw, 0, tid, wreg[0]);
    w4::load_w(pw, n0, n, kw, 1, tid, wreg[1]);
    w4::load_w(pw, n0, n, kw, 2, tid, wreg[2]);
    w4::load_w(pw, n0, n, kw, 3, tid, wreg[3]);
    w4::decode_w(Ws, tid, wreg[0]);
    if (0 < num_k) w4::issue_a(As, x, m, k, 0, tid);
    asm volatile("cp.async.commit_group;\n" ::);
    if (1 < num_k) {
        w4::decode_w(Ws + w4::W_TILE, tid, wreg[1]);
        w4::issue_a(As + w4::A_TILE, x, m, k, 1, tid);
    }
    asm volatile("cp.async.commit_group;\n" ::);

    float accR[w4::NTILES][4];
    float accG[w4::NTILES][4];
#pragma unroll
    for (int i = 0; i < w4::NTILES; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) { accR[i][j] = 0.f; accG[i][j] = 0.f; }

    const uint32_t aBase = w4::sm_addr(As + (16 * warp + (lane & 15)) * w4::A_STRIDE + (lane >> 4) * 8);
    const uint32_t bBase =
        w4::sm_addr(Ws + ((lane & 7) + 8 * (lane >> 4)) * w4::W_STRIDE + 8 * ((lane >> 3) & 1));

    uint32_t afrag[2][4];
    uint32_t bfrag[2][w4::NPAIR][4];

    for (int i = 0; i < num_k; ++i) {
        const int s = i % w4::STAGES;
        asm volatile("cp.async.wait_group 1;\n" ::);
        __syncthreads();

        const uint32_t aSt = aBase + (uint32_t)s * (w4::A_TILE * 2);
        const uint32_t bSt = bBase + (uint32_t)s * (w4::W_TILE * 2);
        w4::ldm_x4(aSt, afrag[0]);
#pragma unroll
        for (int j = 0; j < w4::NPAIR; ++j) w4::ldm_x4(bSt + j * w4::B_PAIR_STRIDE, bfrag[0][j]);

#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int cur = kk & 1;
            if (kk < 3) {
                w4::ldm_x4(aSt + (kk + 1) * 32, afrag[cur ^ 1]);
#pragma unroll
                for (int j = 0; j < w4::NPAIR; ++j)
                    w4::ldm_x4(bSt + (kk + 1) * 32 + j * w4::B_PAIR_STRIDE, bfrag[cur ^ 1][j]);
            }
#pragma unroll
            for (int nt = 0; nt < w4::NTILES; ++nt) {
                const uint32_t* bp = bfrag[cur][nt >> 1];
                const int off = (nt & 1) * 2;
                w4::mma16816(accG[nt], afrag[cur], bp[off], bp[off + 1]);
            }
        }

        if (i & 1) {
            const int g = i >> 1;
#pragma unroll
            for (int nt = 0; nt < w4::NTILES; ++nt) {
                const __half2 sc = *reinterpret_cast<const __half2*>(Ss + g * w4::BN + nt * 8 + 2 * (lane & 3));
                const float2 s2 = __half22float2(sc);
                accR[nt][0] = fmaf(s2.x, accG[nt][0], accR[nt][0]);
                accR[nt][1] = fmaf(s2.y, accG[nt][1], accR[nt][1]);
                accR[nt][2] = fmaf(s2.x, accG[nt][2], accR[nt][2]);
                accR[nt][3] = fmaf(s2.y, accG[nt][3], accR[nt][3]);
                accG[nt][0] = 0.f; accG[nt][1] = 0.f; accG[nt][2] = 0.f; accG[nt][3] = 0.f;
            }
        }

        // No second barrier needed: the refill targets stage (i+2)%3, which is neither the
        // stage being consumed (i%3) nor the one consumed next ((i+1)%3).
        if (i + 2 < num_k) {
            // refill the stage that step i+2 will occupy (not the stage just consumed)
            const int ns = (i + 2) % w4::STAGES;
            w4::decode_w(Ws + ns * w4::W_TILE, tid, wreg[(i + 2) & 3]);
            w4::issue_a(As + ns * w4::A_TILE, x, m, k, i + 2, tid);
            w4::load_w(pw, n0, n, kw, i + 4, tid, wreg[i & 3]);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    }

    if (num_k & 1) {
        const int g = num_k >> 1;
#pragma unroll
        for (int nt = 0; nt < w4::NTILES; ++nt) {
            const __half2 sc = *reinterpret_cast<const __half2*>(Ss + g * w4::BN + nt * 8 + 2 * (lane & 3));
            const float2 s2 = __half22float2(sc);
            accR[nt][0] = fmaf(s2.x, accG[nt][0], accR[nt][0]);
            accR[nt][1] = fmaf(s2.y, accG[nt][1], accR[nt][1]);
            accR[nt][2] = fmaf(s2.x, accG[nt][2], accR[nt][2]);
            accR[nt][3] = fmaf(s2.y, accG[nt][3], accR[nt][3]);
        }
    }

    const int row0 = 16 * warp + (lane >> 2);
    const int coloff = 2 * (lane & 3);
#pragma unroll
    for (int nt = 0; nt < w4::NTILES; ++nt) {
        const int col = n0 + nt * 8 + coloff;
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
    cudaMemcpyAsync(packed_s, scales, static_cast<std::size_t>(n) * (k / W4_GROUP) * sizeof(__half),
                    cudaMemcpyDeviceToDevice, stream);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + w4::BN - 1) / w4::BN, 1, 1);
    w4a16_gemm_kernel<<<grid, w4::NTHREADS, w4::SMEM_BYTES, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
