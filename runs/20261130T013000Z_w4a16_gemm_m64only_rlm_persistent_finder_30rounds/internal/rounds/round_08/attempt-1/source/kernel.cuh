
// W4A16 GEMM (4-bit weights, FP16 activations, FP16 output) on FP16 tensor cores.
// Round 8 = round 7's instruction diet + a real software pipeline (the thing round 7 lost):
//   * KC = 64 (half a scale group) and DOUBLE-BUFFERED shared x/weight tiles, so the cp.async
//     issued for chunk kc+1 has a whole chunk of compute as slack instead of being waited on
//     immediately. Shared: sA[2][64][72] + sB[2][32][72] + ss[32][33] = 31.1 KB -> 3 blocks/SM.
//   * ONE __syncthreads per chunk (was two). The pair-unrolled k loop makes the even chunk the
//     mma_init (zero C) chunk of its 128-k scale group and the odd chunk the flush chunk, so
//     there is no runtime (kc & 1) select anywhere and no fragment-array indexing.
//   * stage address bases are loop-invariant constants; the loop only advances two x pointers
//     (8 uint4 = 64 halves per chunk) and one weight word pointer (8 words per chunk).
// Numerics unchanged from rounds 2-7: sB holds the exact integer (q-8) in FP16, tmp[]
// accumulates one 128-k group in fp32, acc += tmp*scale in fp32, one __float2half_rn.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k

// qweight is [n][k/8] uint32, nibble j of word w holding weight k = 8w + j;
// weight = (nibble - 8) * scales[col][k / 128].
// Called once before any launch, untimed. Writes the weights and scales used by launch_w4a16_gemm.
inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    cudaMemcpyAsync(packed_w, qweight, static_cast<std::size_t>(n) * (k / 8) * sizeof(unsigned int),
                    cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(packed_s, scales, static_cast<std::size_t>(n) * (k / W4_GROUP) * sizeof(__half),
                    cudaMemcpyDeviceToDevice, stream);
}

// ---------------------------------------------------------------------------
// Fast path: grid = n/32, block = 256 threads (8 warps), tile = all 64 rows x 32 columns,
// k staged in double-buffered chunks of KC = 64 halves (half a scale group).
//   warp w: rows 16*(w&3)..+15, block-local columns 16*(w>>2) + {0..7, 8..15} (two n-tiles)
//   lane: gid = lane>>2 (0..7), tig = lane&3 (0..3)
// Shared: sA[2][64][72] fp16 x tiles, sB[2][32][72] fp16 integer weights (q-8), ss[32][33] float
// scales. Row stride 72 halves = 144 B = 9*16 B -> bank = 4*row + word is conflict free for both
// ldmatrix phases, for the 16 B cp.async destination and for the 16 B weight stores.
// 31.1 KB/block -> 3 blocks/SM (24 warps).
// ---------------------------------------------------------------------------
namespace w4k {
constexpr int BM = 64;    // rows per block (whole m)
constexpr int BN = 32;    // columns per block
constexpr int KC = 64;    // k per stage (half a scale group -> 2 stages per scale group)
constexpr int NT = 256;   // threads per block
constexpr int SAP = 72;   // sA row stride in halves (KC + 8 pad, 16 B aligned)
constexpr int SBP = 72;   // sB row stride in halves
constexpr int SGP = 33;   // ss row stride in floats (odd -> scale reads conflict free)
constexpr int SAB = BM * SAP * 2;  // bytes per sA stage (9216)
constexpr int SBB = BN * SBP * 2;  // bytes per sB stage (4608)
}  // namespace w4k

__global__ void __launch_bounds__(w4k::NT, 3) w4a16_gemm_kernel(const __half* __restrict__ x,
                                                               const unsigned int* __restrict__ packed_w,
                                                               const __half* __restrict__ packed_s,
                                                               __half* __restrict__ y, int m, int n, int k) {
    using namespace w4k;
    __shared__ __align__(16) __half sA[2][BM][SAP];  // [stage][row][kk]  x tiles
    __shared__ __align__(16) __half sB[2][BN][SBP];  // [stage][col][kk]  integer weights (q - 8)
    __shared__ float ss[BN][SGP];                    // [col][k/128] raw scales

    const int col0 = blockIdx.x * BN;
    if (col0 >= n) return;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int wrp = t >> 5;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    const int ngrp = k >> 7;   // scale groups
    const int kwords = k >> 3;
    const int NC = k / KC;     // 64-half chunks
    const int NG = NC >> 1;    // pairs of chunks = scale groups

    // per-column scales, staged once per block (consecutive lanes = consecutive columns)
    {
        const int sc = t & 31;
        for (int g = t >> 5; g < ngrp; g += NT / 32)
            ss[sc][g] = __half2float(packed_s[(std::size_t)(col0 + sc) * ngrp + g]);
    }

    // x staging: 2 units of 16 B per thread per chunk. e = t + 256*i, row = e>>3, part = e&7,
    // so the 8 lanes of a shared-store phase cover the 8 units of one padded row (one contiguous
    // 128 B run) and their global reads are one contiguous 128 B run too.
    const int xrow = t >> 3;  // 0..31, second row is xrow + 32
    const int xpart = t & 7;  // uint4 index inside the 64-half chunk
    const int wcol = t & 31;  // block-local column for the weight staging
    const int wq = t >> 5;    // word inside the 64-weight chunk (0..7)

    const bool v0 = xrow < m;
    const bool v1 = xrow + 32 < m;
    const int r0 = v0 ? xrow : m - 1;  // clamped: the copy address must stay in range
    const int r1 = v1 ? xrow + 32 : m - 1;
    const unsigned int bs0 = v0 ? 16u : 0u;  // cp.async src-size: 0 -> 16 B of zeros
    const unsigned int bs1 = v1 ? 16u : 0u;

    const uint4* xp0 = (const uint4*)(x + (std::size_t)r0 * k + xpart * 8);
    const uint4* xp1 = (const uint4*)(x + (std::size_t)r1 * k + xpart * 8);

    // shared destinations / ldmatrix bases: all loop invariant (two stages each)
    const unsigned int dA0 = (unsigned int)__cvta_generic_to_shared(&sA[0][xrow][xpart * 8]);
    const unsigned int dA1 = (unsigned int)__cvta_generic_to_shared(&sA[0][xrow + 32][xpart * 8]);
    const unsigned int dA0b = dA0 + SAB;
    const unsigned int dA1b = dA1 + SAB;

    const unsigned int* wp = packed_w + (std::size_t)(col0 + wcol) * kwords + wq;  // chunk 0's word

    // 8 nibbles -> 8 halves of the exact integer (q - 8): the half with bit pattern 0x6400|v is
    // 1024+v, and subtracting 1032 (Sterbenz, both operands exact) gives v-8 exactly.
    auto deq = [](unsigned int v) -> uint4 {
        const unsigned int even = v & 0x0F0F0F0Fu;
        const unsigned int odd = (v >> 4) & 0x0F0F0F0Fu;
        const unsigned int p0 = __byte_perm(even, odd, 0x5140);  // nibbles 0..3
        const unsigned int p1 = __byte_perm(even, odd, 0x7362);  // nibbles 4..7
        const unsigned int C = 0x64646464u, K = 0x64086408u;
        unsigned int o0 = __byte_perm(p0, C, 0x4140);
        unsigned int o1 = __byte_perm(p0, C, 0x4342);
        unsigned int o2 = __byte_perm(p1, C, 0x4140);
        unsigned int o3 = __byte_perm(p1, C, 0x4342);
        asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(o0) : "r"(K));
        asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(o1) : "r"(K));
        asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(o2) : "r"(K));
        asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(o3) : "r"(K));
        return make_uint4(o0, o1, o2, o3);
    };

    const int arow = 16 * (wrp & 3);    // first row of this warp's 16-row m-tile
    const int nbase = 16 * (wrp >> 2);  // first block-local column of this warp (two n-tiles)
    const int scol = nbase + 2 * tig;   // first column of this lane's accumulator pair

    // ldmatrix A: matrices 0/1 = rows arow+0..7 / +8..15 at k, matrices 2/3 the same at k+8
    const int lrow = arow + (lane & 7) + 8 * ((lane >> 3) & 1);
    const int lcol = 8 * (lane >> 4);
    const unsigned int aaddr0 = (unsigned int)__cvta_generic_to_shared(&sA[0][lrow][lcol]);
    const unsigned int aaddr1 = aaddr0 + SAB;
    // ldmatrix B: matrices 0/1 = columns nbase+0..7 at k / at k+8, matrices 2/3 = columns
    // nbase+8..15 at k / at k+8, so {b0,b1} and {b2,b3} are the two consecutive mma B pairs.
    const int brr = nbase + 8 * (lane >> 4) + (lane & 7);
    const int bcc = 8 * ((lane >> 3) & 1);
    const unsigned int baddr0 = (unsigned int)__cvta_generic_to_shared(&sB[0][brr][bcc]);
    const unsigned int baddr1 = baddr0 + SBB;

    // two explicit fragment register sets, alternated by the unrolled 4-step sequence
    unsigned int a0, a1, a2, a3, b0, b1, b2, b3;          // current k16 step
    unsigned int na0, na1, na2, na3, nb0, nb1, nb2, nb3;  // next k16 step

    auto ldA = [](unsigned int& o0, unsigned int& o1, unsigned int& o2, unsigned int& o3, unsigned int ad) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3)
                     : "r"(ad));
    };
    auto ldB = [](unsigned int& o0, unsigned int& o1, unsigned int& o2, unsigned int& o3, unsigned int ad) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(o0), "=r"(o1), "=r"(o2), "=r"(o3)
                     : "r"(ad));
    };

    float acc0[4], acc1[4];  // scaled, final
    float tmp0[4], tmp1[4];  // one 128-k scale group
    const float zero = 0.f;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc0[i] = 0.f;
        acc1[i] = 0.f;
    }

    // first mma of a group writes tmp from a zero C operand (saves the 8 register zeroing MOVs)
    auto mma_init = [&zero](float& t0, float& t1, float& t2, float& t3, const unsigned int& x0,
                            const unsigned int& x1, const unsigned int& x2, const unsigned int& x3,
                            const unsigned int& y0, const unsigned int& y1) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                     : "=f"(t0), "=f"(t1), "=f"(t2), "=f"(t3)
                     : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(y0), "r"(y1), "f"(zero));
    };
    auto mma_acc = [](float& t0, float& t1, float& t2, float& t3, const unsigned int& x0,
                      const unsigned int& x1, const unsigned int& x2, const unsigned int& x3,
                      const unsigned int& y0, const unsigned int& y1) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(t0), "+f"(t1), "+f"(t2), "+f"(t3)
                     : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(y0), "r"(y1));
    };

    // async x copy of one 64-half chunk into one stage (2 x 16 B per thread)
    auto stage = [&](const uint4* p0, const uint4* p1, unsigned int d0, unsigned int d1) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d0), "l"(p0), "r"(bs0));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(d1), "l"(p1), "r"(bs1));
        asm volatile("cp.async.commit_group;");
    };

    // ---- prologue: chunk 0 -> sA[0] (one group in flight), chunk 0's weights -> sB[0]
    stage(xp0, xp1, dA0, dA1);
    unsigned int pw = wp[0];  // chunk 0
    *(uint4*)&sB[0][wcol][8 * wq] = deq(pw);
    pw = wp[8];  // chunk 1

    // ---- main loop: two chunks (= one 128-k scale group) per iteration
#pragma unroll 1
    for (int g = 0; g < NG; ++g) {
        const bool more = (g + 1 < NG);        // chunk 2g+2 exists
        const bool more3 = (2 * g + 3 < NC);   // chunk 2g+3 exists

        // ================= chunk 2g : compute from stage 0, fill stage 1 =================
        asm volatile("cp.async.wait_group 0;");  // chunk 2g landed (issued one chunk ago)
        __syncthreads();                         // sB[0] visible; chunk 2g-1's reads of stage 1 done
        stage(xp0 + 8, xp1 + 8, dA0b, dA1b);     // chunk 2g+1 -> sA[1], overlaps the compute below
        *(uint4*)&sB[1][wcol][8 * wq] = deq(pw);  // chunk 2g+1 -> sB[1]
        pw = *(more ? wp + 16 : wp + 8);         // chunk 2g+2

        ldA(a0, a1, a2, a3, aaddr0);
        ldB(b0, b1, b2, b3, baddr0);
        ldA(na0, na1, na2, na3, aaddr0 + 32);
        ldB(nb0, nb1, nb2, nb3, baddr0 + 32);
        mma_init(tmp0[0], tmp0[1], tmp0[2], tmp0[3], a0, a1, a2, a3, b0, b1);
        mma_init(tmp1[0], tmp1[1], tmp1[2], tmp1[3], a0, a1, a2, a3, b2, b3);
        ldA(a0, a1, a2, a3, aaddr0 + 64);
        ldB(b0, b1, b2, b3, baddr0 + 64);
        mma_acc(tmp0[0], tmp0[1], tmp0[2], tmp0[3], na0, na1, na2, na3, nb0, nb1);
        mma_acc(tmp1[0], tmp1[1], tmp1[2], tmp1[3], na0, na1, na2, na3, nb2, nb3);
        ldA(na0, na1, na2, na3, aaddr0 + 96);
        ldB(nb0, nb1, nb2, nb3, baddr0 + 96);
        mma_acc(tmp0[0], tmp0[1], tmp0[2], tmp0[3], a0, a1, a2, a3, b0, b1);
        mma_acc(tmp1[0], tmp1[1], tmp1[2], tmp1[3], a0, a1, a2, a3, b2, b3);
        mma_acc(tmp0[0], tmp0[1], tmp0[2], tmp0[3], na0, na1, na2, na3, nb0, nb1);
        mma_acc(tmp1[0], tmp1[1], tmp1[2], tmp1[3], na0, na1, na2, na3, nb2, nb3);

        // ================= chunk 2g+1 : compute from stage 1, fill stage 0 =================
        asm volatile("cp.async.wait_group 0;");  // chunk 2g+1 landed
        __syncthreads();                         // sB[1] visible; chunk 2g's reads of stage 0 done
        stage(more ? xp0 + 16 : xp0 + 8, more ? xp1 + 16 : xp1 + 8, dA0, dA1);  // chunk 2g+2 -> sA[0]
        *(uint4*)&sB[0][wcol][8 * wq] = deq(pw);  // chunk 2g+2 -> sB[0]
        pw = *(more3 ? wp + 24 : wp + 8);         // chunk 2g+3
        xp0 += 16;  // 2 chunks = 128 halves = 16 uint4
        xp1 += 16;
        wp += 16;

        ldA(a0, a1, a2, a3, aaddr1);
        ldB(b0, b1, b2, b3, baddr1);
        ldA(na0, na1, na2, na3, aaddr1 + 32);
        ldB(nb0, nb1, nb2, nb3, baddr1 + 32);
        mma_acc(tmp0[0], tmp0[1], tmp0[2], tmp0[3], a0, a1, a2, a3, b0, b1);
        mma_acc(tmp1[0], tmp1[1], tmp1[2], tmp1[3], a0, a1, a2, a3, b2, b3);
        ldA(a0, a1, a2, a3, aaddr1 + 64);
        ldB(b0, b1, b2, b3, baddr1 + 64);
        mma_acc(tmp0[0], tmp0[1], tmp0[2], tmp0[3], na0, na1, na2, na3, nb0, nb1);
        mma_acc(tmp1[0], tmp1[1], tmp1[2], tmp1[3], na0, na1, na2, na3, nb2, nb3);
        ldA(na0, na1, na2, na3, aaddr1 + 96);
        ldB(nb0, nb1, nb2, nb3, baddr1 + 96);
        mma_acc(tmp0[0], tmp0[1], tmp0[2], tmp0[3], a0, a1, a2, a3, b0, b1);
        mma_acc(tmp1[0], tmp1[1], tmp1[2], tmp1[3], a0, a1, a2, a3, b2, b3);
        mma_acc(tmp0[0], tmp0[1], tmp0[2], tmp0[3], na0, na1, na2, na3, nb0, nb1);
        mma_acc(tmp1[0], tmp1[1], tmp1[2], tmp1[3], na0, na1, na2, na3, nb2, nb3);

        // --- the pair is one 128-k scale group: fold the scale into the final accumulators ---
        const float s00 = ss[scol][g];
        const float s01 = ss[scol + 1][g];
        const float s10 = ss[scol + 8][g];
        const float s11 = ss[scol + 9][g];
        acc0[0] = fmaf(tmp0[0], s00, acc0[0]);
        acc0[1] = fmaf(tmp0[1], s01, acc0[1]);
        acc0[2] = fmaf(tmp0[2], s00, acc0[2]);
        acc0[3] = fmaf(tmp0[3], s01, acc0[3]);
        acc1[0] = fmaf(tmp1[0], s10, acc1[0]);
        acc1[1] = fmaf(tmp1[1], s11, acc1[1]);
        acc1[2] = fmaf(tmp1[2], s10, acc1[2]);
        acc1[3] = fmaf(tmp1[3], s11, acc1[3]);
    }
    asm volatile("cp.async.wait_group 0;");  // no copy may outlive the block's shared memory

    // --- epilogue: one fp16 rounding per output, 4 B stores ---
    const int cbase = col0 + scol;
    const int r = arow + gid;
    if (r < m) *(__half2*)(y + (std::size_t)r * n + cbase) = __floats2half2_rn(acc0[0], acc0[1]);
    if (r + 8 < m)
        *(__half2*)(y + (std::size_t)(r + 8) * n + cbase) = __floats2half2_rn(acc0[2], acc0[3]);
    if (r < m)
        *(__half2*)(y + (std::size_t)r * n + cbase + 8) = __floats2half2_rn(acc1[0], acc1[1]);
    if (r + 8 < m)
        *(__half2*)(y + (std::size_t)(r + 8) * n + cbase + 8) = __floats2half2_rn(acc1[2], acc1[3]);
}

// Generic fallback: keeps every shape working (one thread per output column).
__global__ void w4a16_gemm_fallback_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ qweight,
                                           const __half* __restrict__ scales, __half* __restrict__ y, int n, int k) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (col >= n) return;
    const unsigned int* w = qweight + static_cast<std::size_t>(col) * (k / 8);
    const __half* s = scales + static_cast<std::size_t>(col) * (k / W4_GROUP);
    const __half* xr = x + static_cast<std::size_t>(row) * k;
    float sum = 0.0f;
    for (int word = 0; word < k / 8; ++word) {
        const unsigned int packed = w[word];
        const float scale = __half2float(s[word * 8 / W4_GROUP]);
        for (int j = 0; j < 8; ++j) {
            const float weight = static_cast<float>(static_cast<int>((packed >> (4 * j)) & 15u) - 8) * scale;
            sum += __half2float(xr[word * 8 + j]) * weight;
        }
    }
    y[static_cast<std::size_t>(row) * n + col] = __float2half_rn(sum);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    if (m > 0 && m <= w4k::BM && (n % w4k::BN) == 0 && (k % W4_GROUP) == 0 && (k % w4k::KC) == 0 &&
        k >= 2 * w4k::KC && (k / W4_GROUP) < w4k::SGP) {
        // 3 blocks/SM only fit with the full shared-memory carveout; set once.
        static bool carveout_set = false;
        if (!carveout_set) {
            cudaFuncSetAttribute(w4a16_gemm_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            carveout_set = true;
        }
        w4a16_gemm_kernel<<<n / w4k::BN, w4k::NT, 0, stream>>>(x, packed_w, packed_s, y, m, n, k);
    } else {
        const dim3 grid((n + 255) / 256, m);
        w4a16_gemm_fallback_kernel<<<grid, 256, 0, stream>>>(x, packed_w, packed_s, y, n, k);
    }
}
