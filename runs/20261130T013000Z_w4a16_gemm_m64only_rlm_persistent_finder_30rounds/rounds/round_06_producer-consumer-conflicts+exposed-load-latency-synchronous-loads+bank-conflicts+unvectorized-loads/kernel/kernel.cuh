
// W4A16 GEMM (4-bit weights, FP16 activations, FP16 output) on FP16 tensor cores.
// Round 6 = round 4's structure (256 threads, 8 warps, 64x32 tile, 2 n-tiles per warp,
// KC = 128 = one scale group, register prefetch of the next chunk) with the per-chunk
// instruction count cut:
//   * the B ldmatrix.x4 matrices are reordered to {c0@k, c0@k+8, c1@k, c1@k+8} (c0/c1 = the
//     two 8-column groups), so each mma B operand is a *consecutive* register pair and the
//     compiler stops emitting the 26 IMAD.MOV copies per chunk that round 4 paid.
//   * global x / weight addresses hoisted into per-thread pointers advanced with +=
//     (was ~35 LEA/SHF/IMAD/ISETP per chunk recomputing x + row*k + k0 + part*8).
//   * rows >= m: sA is pre-zeroed once and the staging load/store are predicated, instead of
//     a make_uint4(0,0,0,0) select in every chunk (was 9 CS2R + 6 ISETP per chunk).
//   * scales staged in shared as float -> 4 LDS.32 per group, no per-group cvt.
// Numerics unchanged from rounds 2-5: sB holds the exact integer (q-8) in FP16, tmp[]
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
// ldmatrix phases and both staging stores. 30.3 KB/block -> 3 blocks/SM (24 warps).
// ---------------------------------------------------------------------------
namespace w4k {
constexpr int BM = 64;     // rows per block (whole m)
constexpr int BN = 32;     // columns per block
constexpr int KC = 128;    // k per stage = one scale group
constexpr int NT = 256;    // threads per block
constexpr int SAP = 136;   // sA row stride in halves (KC + 8 pad, 16 B aligned)
constexpr int SBP = 136;   // sB row stride in halves
constexpr int SGP = 33;    // ss row stride in floats (odd -> scale reads conflict free)
constexpr int NSTEP = KC / 16;  // k16 steps per chunk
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
    // x rows >= m are zeroed once here; their staging stores are predicated off below.
    if (m < BM) {
        __half* flat = &sA[0][0];
        for (int i = t; i < (BM - m) * SAP; i += NT) flat[m * SAP + i] = __ushort_as_half((unsigned short)0);
    }

    // staging assignment: 2 rows x 2 x 16 B of x per thread, 1 word per column of weights.
    // 8 consecutive lanes cover one full 128-half row (256 B), so the global read is made of
    // full sectors and the 16 B shared store of those 8 lanes is 128 B contiguous.
    const int xrow = t >> 3;        // 0..31, second row is xrow + 32
    const int xpart = (t & 7) * 2;  // uint4 index inside the 128-half chunk
    const int wcol = t >> 3;        // 0..31 block-local column
    const int wq = t & 7;           // word inside the 128-weight chunk (second word: wq + 8)

    const bool v0 = xrow < m;
    const bool v1 = xrow + 32 < m;
    const int r0 = v0 ? xrow : m - 1;        // clamped: the load address must stay in range
    const int r1 = v1 ? xrow + 32 : m - 1;

    const uint4* xp0 = (const uint4*)(x + (std::size_t)r0 * k + xpart * 8);
    const uint4* xp1 = (const uint4*)(x + (std::size_t)r1 * k + xpart * 8);
    const unsigned int* pwp = packed_w + (std::size_t)(col0 + wcol) * kwords + wq;

    uint4 q0a, q0b, q1a, q1b;
    unsigned int pw0 = 0u, pw1 = 0u;
    q0a = q0b = q1a = q1b = make_uint4(0u, 0u, 0u, 0u);

    auto fetch = [&]() {  // one chunk ahead, held in registers (sA is single buffered)
        if (v0) {
            q0a = xp0[0];
            q0b = xp0[1];
        }
        if (v1) {
            q1a = xp1[0];
            q1b = xp1[1];
        }
        pw0 = pwp[0];
        pw1 = pwp[8];
    };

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

    auto publish = [&]() {
        if (v0) {
            *(uint4*)&sA[xrow][xpart * 8] = q0a;
            *(uint4*)&sA[xrow][xpart * 8 + 8] = q0b;
        }
        if (v1) {
            *(uint4*)&sA[xrow + 32][xpart * 8] = q1a;
            *(uint4*)&sA[xrow + 32][xpart * 8 + 8] = q1b;
        }
        *(uint4*)&sB[wcol][8 * wq] = deq(pw0);
        *(uint4*)&sB[wcol][8 * wq + 64] = deq(pw1);
    };

    const int arow = 16 * (wrp & 3);    // first row of this warp's 16-row m-tile
    const int nbase = 16 * (wrp >> 2);  // first block-local column of this warp (two n-tiles)
    const int scol = nbase + 2 * tig;   // first column of this lane's accumulator pair

    // ldmatrix A: matrices 0/1 = rows arow+0..7 / +8..15 at k, matrices 2/3 the same at k+8
    const int lrow = arow + (lane & 7) + 8 * ((lane >> 3) & 1);
    const int lcol = 8 * (lane >> 4);
    const unsigned int aaddr = (unsigned int)__cvta_generic_to_shared(&sA[lrow][lcol]);
    // ldmatrix B: matrices 0/1 = columns nbase+0..7 at k / at k+8, matrices 2/3 = columns
    // nbase+8..15 at k / at k+8. This order makes {fb[0],fb[1]} and {fb[2],fb[3]} the two
    // consecutive mma B operand pairs (a strided pair cost a register copy per mma).
    const int brr = nbase + 8 * (lane >> 4) + (lane & 7);
    const int bcc = 8 * ((lane >> 3) & 1);
    const unsigned int baddr = (unsigned int)__cvta_generic_to_shared(&sB[brr][bcc]);

    unsigned int fa[2][4];  // A fragments, double buffered
    unsigned int fb[2][4];  // B fragments of both n-tiles, double buffered

    auto loadfrag = [&](int buf, int st) {
        const unsigned int off = (unsigned int)(32 * st);
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(fa[buf][0]), "=r"(fa[buf][1]), "=r"(fa[buf][2]), "=r"(fa[buf][3])
                     : "r"(aaddr + off));
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(fb[buf][0]), "=r"(fb[buf][1]), "=r"(fb[buf][2]), "=r"(fb[buf][3])
                     : "r"(baddr + off));
    };

    float acc[2][4];  // scaled, final
    float tmp[2][4];  // one 128-k scale group
    const float zero = 0.f;

#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[nt][i] = 0.f;

    // first mma of a group writes tmp from a zero C operand (saves the 8 register zeroing MOVs)
    auto mma_init = [&](int nt, int b) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                     : "=f"(tmp[nt][0]), "=f"(tmp[nt][1]), "=f"(tmp[nt][2]), "=f"(tmp[nt][3])
                     : "r"(fa[b][0]), "r"(fa[b][1]), "r"(fa[b][2]), "r"(fa[b][3]), "r"(fb[b][2 * nt]),
                       "r"(fb[b][2 * nt + 1]), "f"(zero));
    };
    auto mma_acc = [&](int nt, int b) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(tmp[nt][0]), "+f"(tmp[nt][1]), "+f"(tmp[nt][2]), "+f"(tmp[nt][3])
                     : "r"(fa[b][0]), "r"(fa[b][1]), "r"(fa[b][2]), "r"(fa[b][3]), "r"(fb[b][2 * nt]),
                       "r"(fb[b][2 * nt + 1]));
    };

    fetch();

#pragma unroll 1
    for (int kc = 0; kc < NC; ++kc) {
        __syncthreads();
        // --- publish the prefetched chunk ---
        publish();
        __syncthreads();
        // --- next chunk's global loads; the 16 mma below cover their latency ---
        if (kc + 1 < NC) {
            xp0 += KC / 8;  // 8 halves per uint4 / per packed word
            xp1 += KC / 8;
            pwp += KC / 8;
            fetch();
        }
        // --- 8 k16 steps, fragments double buffered so the mma never waits on shared ---
        loadfrag(0, 0);
#pragma unroll
        for (int st = 0; st < NSTEP; ++st) {
            if (st + 1 < NSTEP) loadfrag((st + 1) & 1, st + 1);
            const int b = st & 1;
            if (st == 0) {
                mma_init(0, b);
                mma_init(1, b);
            } else {
                mma_acc(0, b);
                mma_acc(1, b);
            }
        }
        // --- chunk == one 128-k scale group: fold the scale into the final accumulators ---
        const float s00 = ss[scol][kc];
        const float s01 = ss[scol + 1][kc];
        const float s10 = ss[scol + 8][kc];
        const float s11 = ss[scol + 9][kc];
        acc[0][0] = fmaf(tmp[0][0], s00, acc[0][0]);
        acc[0][1] = fmaf(tmp[0][1], s01, acc[0][1]);
        acc[0][2] = fmaf(tmp[0][2], s00, acc[0][2]);
        acc[0][3] = fmaf(tmp[0][3], s01, acc[0][3]);
        acc[1][0] = fmaf(tmp[1][0], s10, acc[1][0]);
        acc[1][1] = fmaf(tmp[1][1], s11, acc[1][1]);
        acc[1][2] = fmaf(tmp[1][2], s10, acc[1][2]);
        acc[1][3] = fmaf(tmp[1][3], s11, acc[1][3]);
    }

    // --- epilogue: one fp16 rounding per output, 4 B stores ---
    const int cbase = col0 + scol;
    const int r = arow + gid;
    if (r < m) *(__half2*)(y + (std::size_t)r * n + cbase) = __floats2half2_rn(acc[0][0], acc[0][1]);
    if (r + 8 < m)
        *(__half2*)(y + (std::size_t)(r + 8) * n + cbase) = __floats2half2_rn(acc[0][2], acc[0][3]);
    if (r < m)
        *(__half2*)(y + (std::size_t)r * n + cbase + 8) = __floats2half2_rn(acc[1][0], acc[1][1]);
    if (r + 8 < m)
        *(__half2*)(y + (std::size_t)(r + 8) * n + cbase + 8) = __floats2half2_rn(acc[1][2], acc[1][3]);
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
