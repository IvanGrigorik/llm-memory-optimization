// W4A16 GEMM (4-bit weights, FP16 activations, FP16 output) on FP16 tensor cores.
// Round 4: two n-tiles per warp (one A fragment feeds both mma), a single ldmatrix.x4 for the
// B fragments of both n-tiles, 256 threads / 8 warps, KC = 128 = one scale group, no tmp zeroing
// (the first mma of a group writes with a zero C operand) and a permute + sub.f16x2 dequant.
// Numerics are unchanged from rounds 2-3: sB holds the exact integer (q-8) in FP16, tmp[]
// accumulates one 128-k group in fp32, acc += tmp*scale in fp32, one __float2half_rn per output.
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
// Shared: sA[64][136] fp16 x tile, sB[32][136] fp16 integer weights (q-8), ss[32][33] scales.
// Row stride 136 halves = 272 B = 17*16 B, so bank = 4*row + word is conflict free for the two
// ldmatrix phases and both staging stores. 27.6 KB/block -> 3 blocks/SM (24 warps).
// ---------------------------------------------------------------------------
namespace w4k {
constexpr int BM = 64;     // rows per block (whole m)
constexpr int BN = 32;     // columns per block
constexpr int KC = 128;    // k per stage = one scale group
constexpr int NT = 256;    // threads per block
constexpr int SAP = 136;   // sA row stride in halves (KC + 8 pad, 16 B aligned)
constexpr int SBP = 136;   // sB row stride in halves
constexpr int SGP = 33;    // ss row stride in halves (odd -> scale reads conflict free)
}  // namespace w4k

__global__ void __launch_bounds__(w4k::NT, 3) w4a16_gemm_kernel(const __half* __restrict__ x,
                                                               const unsigned int* __restrict__ packed_w,
                                                               const __half* __restrict__ packed_s,
                                                               __half* __restrict__ y, int m, int n, int k) {
    using namespace w4k;
    __shared__ __align__(16) __half sA[BM][SAP];  // [row][kk]  x tile
    __shared__ __align__(16) __half sB[BN][SBP];  // [block-local col][kk]  integer weights (q - 8)
    __shared__ __half ss[BN][SGP];                // [col][k/128] raw scales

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

    // per-column scales: staged once per block (coalesced: consecutive idx = consecutive memory)
    for (int idx = t; idx < BN * ngrp; idx += NT) {
        const int col = idx / ngrp;
        const int g = idx - col * ngrp;
        ss[col][g] = packed_s[(std::size_t)(col0 + col) * ngrp + g];
    }

    // staging assignment: 4 x 16 B of x + 2 words of weights per thread and chunk.
    // 16 consecutive lanes cover one full 128-half row segment; 8 consecutive lanes cover
    // 8 words of one column, so both reads are made of full 32 B sectors.
    const int xrow = t >> 4;   // 0..15 (rows xrow + 16*i for i = 0..3)
    const int xpart = t & 15;  // 16 B part inside the 128-half chunk
    const int wcol = t >> 3;   // 0..31 block-local column
    const int wq = t & 7;      // word inside the 128-weight chunk (second word is wq + 8)

    uint4 px[4];
    unsigned int pw[2];

    auto fetch = [&](int k0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = xrow + 16 * i;
            if (row < m) {
                px[i] = *(const uint4*)(x + (std::size_t)row * k + k0 + xpart * 8);
            } else {
                px[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        const std::size_t wb = (std::size_t)(col0 + wcol) * kwords + (k0 >> 3) + wq;
        pw[0] = packed_w[wb];
        pw[1] = packed_w[wb + 8];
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
#pragma unroll
        for (int i = 0; i < 4; ++i) *(uint4*)&sA[xrow + 16 * i][xpart * 8] = px[i];
        *(uint4*)&sB[wcol][8 * wq] = deq(pw[0]);
        *(uint4*)&sB[wcol][8 * wq + 64] = deq(pw[1]);
    };

    const int arow = 16 * (wrp & 3);    // first row of this warp's 16-row m-tile
    const int nbase = 16 * (wrp >> 2);  // first block-local column of this warp (two n-tiles)
    const int scol = nbase + 2 * tig;   // first column of this lane's accumulator pair

    // ldmatrix A: matrices 0/1 = rows arow+0..7 / +8..15 at k, matrices 2/3 the same at k+8
    const int lrow = arow + (lane & 7) + 8 * ((lane >> 3) & 1);
    const int lcol = 8 * (lane >> 4);
    const unsigned int aaddr = (unsigned int)__cvta_generic_to_shared(&sA[lrow][lcol]);
    // ldmatrix B: matrices 0/1 = columns nbase+0..7 / nbase+8..15 at k, 2/3 the same at k+8
    const int brr = nbase + (lane & 7) + 8 * ((lane >> 3) & 1);
    const int bcc = 8 * (lane >> 4);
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
                     : "r"(fa[b][0]), "r"(fa[b][1]), "r"(fa[b][2]), "r"(fa[b][3]), "r"(fb[b][nt]),
                       "r"(fb[b][nt + 2]), "f"(zero));
    };
    auto mma_acc = [&](int nt, int b) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(tmp[nt][0]), "+f"(tmp[nt][1]), "+f"(tmp[nt][2]), "+f"(tmp[nt][3])
                     : "r"(fa[b][0]), "r"(fa[b][1]), "r"(fa[b][2]), "r"(fa[b][3]), "r"(fb[b][nt]),
                       "r"(fb[b][nt + 2]));
    };

    fetch(0);

#pragma unroll 1
    for (int kc = 0; kc < NC; ++kc) {
        const int k0 = kc * KC;
        __syncthreads();
        // --- publish the prefetched chunk ---
        publish();
        __syncthreads();
        // --- next chunk's global loads; the 16 mma below cover their latency ---
        if (kc + 1 < NC) fetch(k0 + KC);
        // --- 8 k16 steps, fragments double buffered so the mma never waits on shared ---
        loadfrag(0, 0);
#pragma unroll
        for (int st = 0; st < 8; ++st) {
            if (st + 1 < 8) loadfrag((st + 1) & 1, st + 1);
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
        const float s00 = __half2float(ss[scol][kc]);
        const float s01 = __half2float(ss[scol + 1][kc]);
        const float s10 = __half2float(ss[scol + 8][kc]);
        const float s11 = __half2float(ss[scol + 9][kc]);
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
        k >= w4k::KC && (k / W4_GROUP) <= w4k::SGP) {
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
