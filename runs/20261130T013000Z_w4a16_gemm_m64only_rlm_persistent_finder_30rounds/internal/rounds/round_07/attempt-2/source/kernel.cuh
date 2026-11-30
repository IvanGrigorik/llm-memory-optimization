
// W4A16 GEMM (4-bit weights, FP16 activations, FP16 output) on FP16 tensor cores.
// Round 7 = round 6 with a pure instruction-count / register-pressure diet (no tiling,
// KC, grid, launch geometry or numerics change):
//   * the double-buffered fragment arrays (fa[2][4]/fb[2][4], indexed by a runtime `st & 1`)
//     are replaced by two explicit named register sets used in a strictly alternating,
//     fully unrolled 8-step sequence -> no IMAD.MOV fragment copies.
//   * x staging goes through cp.async.cg (4 x 16 B issues, zero fill for rows >= m) instead of
//     4 LDG + 4 STS; that also frees the 16 register-prefetch registers. commit_group +
//     wait_group 0 immediately before the second __syncthreads of the chunk.
//   * the `if (kc + 1 < NC)` tail branch is gone: the weight prefetch indexes with
//     onext = min(kc + 1, NC - 1) (a redundant refetch of the last chunk, harmless).
//   * the sA staging map now has the 8 lanes of a phase write 16-B units 0..7 of one padded
//     row (one contiguous 128 B run per shared store phase instead of stride 2) and read one
//     contiguous 128 B run per global instruction (was a half-sector stride-2 pattern).
// Numerics unchanged from rounds 2-6: sB holds the exact integer (q-8) in FP16, tmp[]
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
// Fast path: grid = n/32, block = 256 threads (8 warps).
//   block tile = all 64 rows x 32 columns, k staged in chunks of KC = 128 (= one scale group)
//   warp w: rows 16*(w&3)..+15, block-local columns 16*(w>>2) + {0..7, 8..15} (two n-tiles)
//   lane: gid = lane>>2 (0..7), tig = lane&3 (0..3)
// Shared: sA[64][136] fp16 x tile, sB[32][136] fp16 integer weights (q-8), ss[32][33] float scales.
// Row stride 136 halves = 272 B = 17*16 B, so bank = 4*row + word is conflict free for the two
// ldmatrix phases and for the staging stores (8 lanes of a phase cover 8 consecutive 16-B units
// of one row). 30.3 KB/block -> 3 blocks/SM (24 warps).
// ---------------------------------------------------------------------------
namespace w4k {
constexpr int BM = 64;     // rows per block (whole m)
constexpr int BN = 32;     // columns per block
constexpr int KC = 128;    // k per stage = one scale group
constexpr int NT = 256;    // threads per block
constexpr int SAP = 136;   // sA row stride in halves (KC + 8 pad, 16 B aligned)
constexpr int SBP = 136;   // sB row stride in halves
constexpr int SGP = 33;    // ss row stride in floats (odd -> scale reads conflict free)
}  // namespace w4k

__global__ void __launch_bounds__(w4k::NT, 3) w4a16_gemm_kernel(const __half* __restrict__ x,
                                                               const unsigned int* __restrict__ packed_w,
                                                               const __half* __restrict__ packed_s,
                                                               __half* __restrict__ y, int m, int n, int k) {
    using namespace w4k;
    __shared__ __align__(16) __half sA[BM][SAP];  // [row][kk]  x tile
    __shared__ __align__(16) __half sB[BN][SBP];  // [block-local col][kk]  integer weights (q - 8)
    __shared__ float ss[BN][SGP];                 // [col][k/128] raw scales

    const int col0 = blockIdx.x * BN;
    if (col0 >= n) return;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int wrp = t >> 5;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    const int ngrp = k >> 7;
    const int kwords = k >> 3;
    const int NC = k / KC;

    // per-column scales, staged once per block (consecutive lanes = consecutive columns)
    {
        const int sc = t & 31;
        for (int g = t >> 5; g < ngrp; g += NT / 32)
            ss[sc][g] = __half2float(packed_s[(std::size_t)(col0 + sc) * ngrp + g]);
    }

    // staging assignment: 2 rows x 2 x 16 B of x per thread (units xpart and xpart+8 of a
    // 128-half row), 2 weight words per thread (words wq and wq+8 of a 128-weight chunk).
    // The 8 lanes of a shared-store phase cover 8 consecutive 16-B units of one padded row,
    // i.e. one contiguous 128 B run, and their global reads are one contiguous 128 B run too.
    const int xrow = t >> 3;   // 0..31, second row is xrow + 32
    const int xpart = t & 7;   // uint4 index inside the 128-half chunk
    const int wcol = t >> 3;   // 0..31 block-local column
    const int wq = t & 7;      // word inside the 128-weight chunk (second word: wq + 8)

    const bool v0 = xrow < m;
    const bool v1 = xrow + 32 < m;
    const int r0 = v0 ? xrow : m - 1;  // clamped: the copy address must stay in range
    const int r1 = v1 ? xrow + 32 : m - 1;
    const unsigned int bs0 = v0 ? 16u : 0u;  // cp.async src-size: 0 -> 16 B of zeros
    const unsigned int bs1 = v1 ? 16u : 0u;

    const uint4* xp0 = (const uint4*)(x + (std::size_t)r0 * k + xpart * 8);
    const uint4* xp1 = (const uint4*)(x + (std::size_t)r1 * k + xpart * 8);

    // shared destinations are loop invariant
    const unsigned int sa0 = (unsigned int)__cvta_generic_to_shared(&sA[xrow][xpart * 8]);
    const unsigned int sa1 = (unsigned int)__cvta_generic_to_shared(&sA[xrow][xpart * 8 + 64]);
    const unsigned int sa2 = (unsigned int)__cvta_generic_to_shared(&sA[xrow + 32][xpart * 8]);
    const unsigned int sa3 = (unsigned int)__cvta_generic_to_shared(&sA[xrow + 32][xpart * 8 + 64]);

    const unsigned int* pwp = packed_w + (std::size_t)(col0 + wcol) * kwords + wq;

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
    const unsigned int aaddr = (unsigned int)__cvta_generic_to_shared(&sA[lrow][lcol]);
    // ldmatrix B: matrices 0/1 = columns nbase+0..7 at k / at k+8, matrices 2/3 = columns
    // nbase+8..15 at k / at k+8, so {b0,b1} and {b2,b3} are the two consecutive mma B pairs.
    const int brr = nbase + 8 * (lane >> 4) + (lane & 7);
    const int bcc = 8 * ((lane >> 3) & 1);
    const unsigned int baddr = (unsigned int)__cvta_generic_to_shared(&sB[brr][bcc]);

    // two explicit fragment register sets, alternated by the unrolled 8-step sequence
    unsigned int a0, a1, a2, a3, b0, b1, b2, b3;        // current k16 step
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

    // chunk 0's weight words, held in registers across the first iteration
    unsigned int pw0 = pwp[0];
    unsigned int pw1 = pwp[8];

#pragma unroll 1
    for (int kc = 0; kc < NC; ++kc) {
        __syncthreads();
        // --- publish the prefetched weight words ---
        *(uint4*)&sB[wcol][8 * wq] = deq(pw0);
        *(uint4*)&sB[wcol][8 * wq + 64] = deq(pw1);
        // --- x tile: async copy straight into shared (no register staging) ---
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa0), "l"(xp0), "r"(bs0));
        asm volatile("cp.async.cg.shared.global [%0], [%1+128], 16, %2;" ::"r"(sa1), "l"(xp0), "r"(bs0));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sa2), "l"(xp1), "r"(bs1));
        asm volatile("cp.async.cg.shared.global [%0], [%1+128], 16, %2;" ::"r"(sa3), "l"(xp1), "r"(bs1));
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();
        // --- next chunk's weight words (clamped index: no tail branch), x pointers advance ---
        const int onext = (kc + 1 < NC) ? (kc + 1) : (NC - 1);
        pw0 = pwp[onext * 16];
        pw1 = pwp[onext * 16 + 8];
        xp0 += 16;  // KC halves = 16 uint4 = 256 B
        xp1 += 16;

        // --- 8 k16 steps, two named fragment sets strictly alternating ---
        ldA(a0, a1, a2, a3, aaddr);
        ldB(b0, b1, b2, b3, baddr);
        ldA(na0, na1, na2, na3, aaddr + 32);
        ldB(nb0, nb1, nb2, nb3, baddr + 32);
        mma_init(tmp0[0], tmp0[1], tmp0[2], tmp0[3], a0, a1, a2, a3, b0, b1);
        mma_init(tmp1[0], tmp1[1], tmp1[2], tmp1[3], a0, a1, a2, a3, b2, b3);
        ldA(a0, a1, a2, a3, aaddr + 64);
        ldB(b0, b1, b2, b3, baddr + 64);
        mma_acc(tmp0[0], tmp0[1], tmp0[2], tmp0[3], na0, na1, na2, na3, nb0, nb1);
        mma_acc(tmp1[0], tmp1[1], tmp1[2], tmp1[3], na0, na1, na2, na3, nb2, nb3);
        ldA(na0, na1, na2, na3, aaddr + 96);
        ldB(nb0, nb1, nb2, nb3, baddr + 96);
        mma_acc(tmp0[0], tmp0[1], tmp0[2], tmp0[3], a0, a1, a2, a3, b0, b1);
        mma_acc(tmp1[0], tmp1[1], tmp1[2], tmp1[3], a0, a1, a2, a3, b2, b3);
        ldA(a0, a1, a2, a3, aaddr + 128);
        ldB(b0, b1, b2, b3, baddr + 128);
        mma_acc(tmp0[0], tmp0[1], tmp0[2], tmp0[3], na0, na1, na2, na3, nb0, nb1);
        mma_acc(tmp1[0], tmp1[1], tmp1[2], tmp1[3], na0, na1, na2, na3, nb2, nb3);
        ldA(na0, na1, na2, na3, aaddr + 160);
        ldB(nb0, nb1, nb2, nb3, baddr + 160);
        mma_acc(tmp0[0], tmp0[1], tmp0[2], tmp0[3], a0, a1, a2, a3, b0, b1);
        mma_acc(tmp1[0], tmp1[1], tmp1[2], tmp1[3], a0, a1, a2, a3, b2, b3);
        ldA(a0, a1, a2, a3, aaddr + 192);
        ldB(b0, b1, b2, b3, baddr + 192);
        mma_acc(tmp0[0], tmp0[1], tmp0[2], tmp0[3], na0, na1, na2, na3, nb0, nb1);
        mma_acc(tmp1[0], tmp1[1], tmp1[2], tmp1[3], na0, na1, na2, na3, nb2, nb3);
        ldA(na0, na1, na2, na3, aaddr + 224);
        ldB(nb0, nb1, nb2, nb3, baddr + 224);
        mma_acc(tmp0[0], tmp0[1], tmp0[2], tmp0[3], a0, a1, a2, a3, b0, b1);
        mma_acc(tmp1[0], tmp1[1], tmp1[2], tmp1[3], a0, a1, a2, a3, b2, b3);
        mma_acc(tmp0[0], tmp0[1], tmp0[2], tmp0[3], na0, na1, na2, na3, nb0, nb1);
        mma_acc(tmp1[0], tmp1[1], tmp1[2], tmp1[3], na0, na1, na2, na3, nb2, nb3);

        // --- chunk == one 128-k scale group: fold the scale into the final accumulators ---
        const float s00 = ss[scol][kc];
        const float s01 = ss[scol + 1][kc];
        const float s10 = ss[scol + 8][kc];
        const float s11 = ss[scol + 9][kc];
        acc0[0] = fmaf(tmp0[0], s00, acc0[0]);
        acc0[1] = fmaf(tmp0[1], s01, acc0[1]);
        acc0[2] = fmaf(tmp0[2], s00, acc0[2]);
        acc0[3] = fmaf(tmp0[3], s01, acc0[3]);
        acc1[0] = fmaf(tmp1[0], s10, acc1[0]);
        acc1[1] = fmaf(tmp1[1], s11, acc1[1]);
        acc1[2] = fmaf(tmp1[2], s10, acc1[2]);
        acc1[3] = fmaf(tmp1[3], s11, acc1[3]);
    }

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
        k >= w4k::KC && (k / W4_GROUP) < w4k::SGP) {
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
