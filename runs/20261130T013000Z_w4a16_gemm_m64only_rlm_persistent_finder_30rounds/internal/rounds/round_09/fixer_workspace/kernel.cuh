
// W4A16 GEMM (4-bit weights, FP16 activations, FP16 output) on FP16 tensor cores.
// Round 9 = round 7 (instruction diet) with the x staging put back on register-prefetch
// LDG + STS (round 6's fetch()/publish(), the fastest measured scheme). cp.async is gone.
// Per chunk (KC = 128 = one scale group, single-buffered shared, two barriers):
//   __syncthreads();  publish();  __syncthreads();  fetch();  8 x ldmatrix.x4 + 16 x mma;
//   acc += tmp * ss  (fp32).  fetch() issues all 6 LDGs (4 x LDG.128 of x for chunk kc+1,
//   2 x LDG.32 of weight words) before any use, and the 16 mma cover their latency.
// Kept from round 7: named fragment register sets a/na, b/nb in one fully unrolled 8-step
// ldmatrix+mma sequence, the conflict-free staging map (xpart = lane & 7, second 16-B unit at
// +64 halves; wcol = t >> 3, wq = t & 7, stores at 8*wq and 8*wq+64), strides 136,
// byte_perm + sub.rn.f16x2 dequant, mma_init (zero C), fp32 group scale fold, epilogue,
// prepare, fallback kernel and launch geometry (grid n/32, 256 threads, launch_bounds(256,3)).
// New here: the scales live as ss[group][column] (stride 34) so a lane reads its two adjacent
// scales with ONE 64-bit shared load instead of two 32-bit ones.
// Numerics unchanged: sB holds the exact integer (q-8) in FP16, tmp[] accumulates one 128-k
// group in fp32, acc += tmp*scale in fp32, one final __float2half_rn.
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
// Shared: sA[64][136] fp16 x tile, sB[32][136] fp16 integer weights (q-8), ss[33][34] float
// scales indexed [group][column]. Row stride 136 halves = 272 B = 17*16 B, so bank = 4*row +
// word is conflict free for the two ldmatrix phases and for the staging stores (8 lanes of a
// phase cover 8 consecutive 16-B units of one row). ~29.9 KB/block -> 3 blocks/SM (24 warps).
// ---------------------------------------------------------------------------
namespace w4k {
constexpr int BM = 64;     // rows per block (whole m)
constexpr int BN = 32;     // columns per block
constexpr int KC = 128;    // k per stage = one scale group
constexpr int NT = 256;    // threads per block
constexpr int SAP = 136;   // sA row stride in halves (KC + 8 pad, 16 B aligned)
constexpr int SBP = 136;   // sB row stride in halves
constexpr int SGR = 33;    // ss rows = scale groups (+1 pad)
constexpr int SGC = 34;    // ss columns: even stride -> adjacent scales load as one LDS.64
}  // namespace w4k

__global__ void __launch_bounds__(w4k::NT, 3) w4a16_gemm_kernel(const __half* __restrict__ x,
                                                               const unsigned int* __restrict__ packed_w,
                                                               const __half* __restrict__ packed_s,
                                                               __half* __restrict__ y, int m, int n, int k) {
    using namespace w4k;
    __shared__ __align__(16) __half sA[BM][SAP];  // [row][kk]  x tile
    __shared__ __align__(16) __half sB[BN][SBP];  // [block-local col][kk]  integer weights (q - 8)
    __shared__ __align__(16) float ss[SGR][SGC];  // [group][block-local col] raw scales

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

    // per-column scales, staged once per block as [group][column]
    {
        const int sc = t & 31;
        for (int g = t >> 5; g < ngrp; g += NT / 32)
            ss[g][sc] = __half2float(packed_s[(std::size_t)(col0 + sc) * ngrp + g]);
    }

    // staging assignment: 2 rows x 2 x 16 B of x per thread (units xpart and xpart+8 of a
    // 128-half row), 2 weight words per thread (words wq and wq+8 of a 128-weight chunk).
    // The 8 lanes of a shared-store phase cover 8 consecutive 16-B units of one padded row,
    // i.e. one contiguous 128 B run, and their global reads are one contiguous 128 B run too.
    const int xrow = t >> 3;   // 0..31, second row is xrow + 32
    const int xpart = t & 7;   // uint4 index inside the 128-half chunk
    const int wcol = t >> 3;   // 0..31 block-local column
    const int wq = t & 7;      // word inside the 128-weight chunk (second word: wq + 8)

    // rows >= m load the clamped row m-1 and store it as well; their outputs are dropped by the
    // epilogue guards, so neither the load nor the store needs a predicate.
    const int r0 = (xrow < m) ? xrow : (m - 1);
    const int r1 = (xrow + 32 < m) ? (xrow + 32) : (m - 1);

    const uint4* xp0 = (const uint4*)(x + (std::size_t)r0 * k + xpart * 8);
    const uint4* xp1 = (const uint4*)(x + (std::size_t)r1 * k + xpart * 8);

    // shared destinations are loop invariant (u32 shared-window addresses)
    const unsigned int sa0 = (unsigned int)__cvta_generic_to_shared(&sA[xrow][xpart * 8]);
    const unsigned int sa1 = (unsigned int)__cvta_generic_to_shared(&sA[xrow][xpart * 8 + 64]);
    const unsigned int sa2 = (unsigned int)__cvta_generic_to_shared(&sA[xrow + 32][xpart * 8]);
    const unsigned int sa3 = (unsigned int)__cvta_generic_to_shared(&sA[xrow + 32][xpart * 8 + 64]);
    const unsigned int sb0 = (unsigned int)__cvta_generic_to_shared(&sB[wcol][8 * wq]);
    const unsigned int sb1 = (unsigned int)__cvta_generic_to_shared(&sB[wcol][8 * wq + 64]);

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
    unsigned int a0, a1, a2, a3, b0, b1, b2, b3;          // current k16 step
    unsigned int na0, na1, na2, na3, nb0, nb1, nb2, nb3;  // next k16 step

    // the next chunk's staging payload, held in registers across one whole chunk
    uint4 q0a, q0b, q1a, q1b;
    unsigned int pw0, pw1;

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
    auto sts128 = [](unsigned int ad, unsigned int x0, unsigned int x1, unsigned int x2, unsigned int x3) {
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(ad), "r"(x0), "r"(x1), "r"(x2), "r"(x3));
    };

    // registers -> shared: 4 x STS.128 of x + 2 x STS.128 of the dequantized weights
    auto publish = [&]() {
        sts128(sa0, q0a.x, q0a.y, q0a.z, q0a.w);
        sts128(sa1, q0b.x, q0b.y, q0b.z, q0b.w);
        sts128(sa2, q1a.x, q1a.y, q1a.z, q1a.w);
        sts128(sa3, q1b.x, q1b.y, q1b.z, q1b.w);
        const uint4 d0 = deq(pw0);
        sts128(sb0, d0.x, d0.y, d0.z, d0.w);
        const uint4 d1 = deq(pw1);
        sts128(sb1, d1.x, d1.y, d1.z, d1.w);
    };

    // all 6 LDGs of the next chunk issued together, well before their use
    auto fetch = [&]() {
        xp0 += 16;  // KC halves = 16 uint4 = 256 B
        xp1 += 16;
        pwp += 16;  // KC weights = 16 words
        q0a = xp0[0];
        q0b = xp0[8];
        q1a = xp1[0];
        q1b = xp1[8];
        pw0 = pwp[0];
        pw1 = pwp[8];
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

    // 8 k16 steps of the chunk (two named fragment sets strictly alternating) + scale fold
    auto compute = [&](int kc) {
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

        // chunk == one 128-k scale group: fold the scale into the final accumulators
        const float2 s0 = *(const float2*)&ss[kc][scol];      // columns scol, scol+1
        const float2 s1 = *(const float2*)&ss[kc][scol + 8];  // columns scol+8, scol+9
        acc0[0] = fmaf(tmp0[0], s0.x, acc0[0]);
        acc0[1] = fmaf(tmp0[1], s0.y, acc0[1]);
        acc0[2] = fmaf(tmp0[2], s0.x, acc0[2]);
        acc0[3] = fmaf(tmp0[3], s0.y, acc0[3]);
        acc1[0] = fmaf(tmp1[0], s1.x, acc1[0]);
        acc1[1] = fmaf(tmp1[1], s1.y, acc1[1]);
        acc1[2] = fmaf(tmp1[2], s1.x, acc1[2]);
        acc1[3] = fmaf(tmp1[3], s1.y, acc1[3]);
    };

    // prologue: chunk 0 into registers
    q0a = xp0[0];
    q0b = xp0[8];
    q1a = xp1[0];
    q1b = xp1[8];
    pw0 = pwp[0];
    pw1 = pwp[8];

#pragma unroll 1
    for (int kc = 0; kc < NC - 1; ++kc) {
        __syncthreads();  // chunk kc-1's compute finished reading sA/sB
        publish();
        __syncthreads();  // tile visible to the whole block
        fetch();          // chunk kc+1, latency hidden by the 16 mma below
        compute(kc);
    }
    // last chunk: publish what the final loop iteration fetched, no further fetch
    __syncthreads();
    publish();
    __syncthreads();
    compute(NC - 1);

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
        k >= w4k::KC && (k / W4_GROUP) < w4k::SGR) {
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
