// W4A16 GEMM (4-bit weights, FP16 activations, FP16 output) on FP16 tensor cores.
// Round 10 = round 9's inner loop with the k range split in half across two blocks, so the warp
// count doubles (2752 -> 5504) and the grid (2 * n/32 = 688 blocks) is still ONE wave: at
// 5 blocks/SM there are 710 slots (688 <= 710) and 40 warps/SM instead of 18.2. 4 blocks/SM was
// rejected on purpose: 688 > 568 slots would need two waves and the 120-block tail at
// 1 block/SM would cancel the gain.
//   * KC = 64 = half a scale group: mma_init (zero C) on the even chunk writes tmp, mma_acc on
//     the odd chunk continues it, and the fp32 scale fold runs once per 128-k group.
//   * the x prefetch shrinks to 2 uint4 per thread (was 4) and the fragment double buffering is
//     dropped (one a/b set, loaded right before its mma) so 5 blocks/SM fit in registers.
//   * each block writes its 2x4 fp32 accumulators to g_part; w4a16_reduce_kernel adds the two
//     k halves and rounds once to FP16.
// Numerics unchanged: sB holds the exact integer (q-8) in FP16, tmp[] accumulates one 128-k
// group in fp32, acc += tmp*scale in fp32, one final rounding per output.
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

namespace w4k {
constexpr int BM = 64;      // rows per block (whole m)
constexpr int BN = 32;      // columns per block
constexpr int KC = 64;      // k per stage = half a scale group
constexpr int NT = 256;     // threads per block (8 warps)
constexpr int SBP = 72;     // row stride in halves of both the x and the weight tile
constexpr int SGR = 17;     // ss rows = scale groups per k half (+1 pad), k <= 4096
constexpr int SGC = 34;     // ss columns: even stride -> two scales load as one LDS.64
constexpr int NTILE = 352;  // column tiles the partial buffer holds
constexpr int OFF_A1 = 32 * SBP * 2;      // 4608 B: sA row + 32
constexpr int OFF_B = BM * SBP * 2;       // 9216 B: first weight row of sAB
}  // namespace w4k

// fp32 partial sums of the two k halves: [half][column tile][row][block-local column]
__device__ float g_part[2][w4k::NTILE][w4k::BM][w4k::BN];

// ---------------------------------------------------------------------------
// Fast path: grid = 2 * n/32, block = 256 threads (8 warps).
//   block tile = all 64 rows x 32 columns x half of k (kh = k/2)
//   warp w: rows 16*(w&3)..+15, block-local columns 16*(w>>2) + {0..7, 8..15} (two n-tiles)
//   lane: gid = lane>>2 (0..7), tig = lane&3 (0..3)
// Shared: one array sAB[96][72] fp16 - rows 0..63 the x tile, rows 64..95 the integer weights
// (q-8) - plus ss[17][34] float scales indexed [group][column]. Row stride 72 halves = 144 B =
// 9*16 B, so bank = 4*row + word is conflict free for both ldmatrix phases and for the staging
// stores (8 lanes of a phase cover 8 consecutive 16-B units of one row). 16136 B/block.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(w4k::NT, 5) w4a16_gemm_kernel(const __half* __restrict__ x,
                                                               const unsigned int* __restrict__ packed_w,
                                                               const __half* __restrict__ packed_s,
                                                               __half* __restrict__ y, int m, int n, int k) {
    using namespace w4k;
    __shared__ __align__(16) __half sAB[BM + BN][SBP];  // [row < BM: x][row >= BM: weights]
    __shared__ __align__(16) float ss[SGR][SGC];        // [group][block-local col] raw scales
    static_assert(OFF_A1 == 4608 && OFF_B == 9216, "the shared-store offsets below are literal");
    (void)y;  // the k-half partials go to g_part; y is written by the reduce kernel

    const int hp = blockIdx.x & 1;  // k half
    const int tile = blockIdx.x >> 1;
    const int col0 = tile * BN;
    if (col0 >= n) return;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int wrp = t >> 5;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    const int ngrp = k >> 7;
    const int kh = k >> 1;   // 2048
    const int kwords = k >> 3;
    const int NG = k >> 8;   // scale groups in this k half (NC/2, NC = kh/KC chunks)

    // half-local scales, staged once per block as [group][column]
    {
        const int sc = t & 31;
        for (int g = t >> 5; g < NG; g += NT / 32)
            ss[g][sc] = __half2float(packed_s[(std::size_t)(col0 + sc) * ngrp + hp * NG + g]);
    }

    // staging assignment: one 16 B unit of x for row xrow and one for row xrow + 32 (a 64-half
    // row is 8 units, covered by 8 lanes); one weight word per thread (a 64-weight chunk is 8
    // words per column, 32 columns = 256 words = 256 threads). part is the unit and the word
    // index alike, so the weight store lands at the same column offset as the x store.
    const int xrow = t >> 3;  // 0..31, second row is xrow + 32
    const int part = t & 7;   // uint4 index inside the 64-half chunk == word inside the chunk
    const int wcol = t >> 3;  // 0..31 block-local column

    // rows >= m load the clamped row m-1 and store it as well; their partials are never read by
    // the reduce kernel, so neither the load nor the store needs a predicate.
    const int r0 = (xrow < m) ? xrow : (m - 1);
    const int r1 = (xrow + 32 < m) ? (xrow + 32) : (m - 1);

    const uint4* xp0 = (const uint4*)(x + (std::size_t)r0 * k + hp * kh + part * 8);
    const uint4* xp1 = (const uint4*)(x + (std::size_t)r1 * k + hp * kh + part * 8);

    // one shared base address: the x row-32 store and the weight store are constant offsets away
    const unsigned int sbase = (unsigned int)__cvta_generic_to_shared(&sAB[xrow][part * 8]);

    const unsigned int* pwp = packed_w + (std::size_t)(col0 + wcol) * kwords + hp * (kh / 8) + part;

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
    const unsigned int aaddr = (unsigned int)__cvta_generic_to_shared(&sAB[lrow][lcol]);
    // ldmatrix B: matrices 0/1 = columns nbase+0..7 at k / at k+8, matrices 2/3 = columns
    // nbase+8..15 at k / at k+8, so {b0,b1} and {b2,b3} are the two consecutive mma B pairs.
    const int brr = BM + nbase + 8 * (lane >> 4) + (lane & 7);
    const int bcc = 8 * ((lane >> 3) & 1);
    const unsigned int baddr = (unsigned int)__cvta_generic_to_shared(&sAB[brr][bcc]);

    unsigned int a0, a1, a2, a3, b0, b1, b2, b3;  // current k16 step fragments

    // the next chunk's staging payload, held in registers across one whole chunk
    uint4 q0, q1;
    unsigned int pw0;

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

    // registers -> shared: 2 x STS.128 of x (rows xrow and xrow+32) + 1 x STS.128 of the
    // dequantized weight word (row BM + wcol, same column offset as the x store)
    auto publish = [&]() {
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(sbase), "r"(q0.x), "r"(q0.y), "r"(q0.z),
                     "r"(q0.w));
        asm volatile("st.shared.v4.u32 [%0+4608], {%1,%2,%3,%4};" ::"r"(sbase), "r"(q1.x), "r"(q1.y),
                     "r"(q1.z), "r"(q1.w));
        const uint4 d0 = deq(pw0);
        asm volatile("st.shared.v4.u32 [%0+9216], {%1,%2,%3,%4};" ::"r"(sbase), "r"(d0.x), "r"(d0.y),
                     "r"(d0.z), "r"(d0.w));
    };
    // all 3 LDGs of the next chunk issued together, well before their use
    auto fetch = [&]() {
        xp0 += 8;  // KC halves = 8 uint4 = 128 B
        xp1 += 8;
        pwp += 8;  // KC weights = 8 words
        q0 = xp0[0];
        q1 = xp1[0];
        pw0 = pwp[0];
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

    // 4 k16 steps of one 64-k chunk; init == true opens a new 128-k scale group
    auto steps = [&](bool init) {
        ldA(a0, a1, a2, a3, aaddr);
        ldB(b0, b1, b2, b3, baddr);
        if (init) {
            mma_init(tmp0[0], tmp0[1], tmp0[2], tmp0[3], a0, a1, a2, a3, b0, b1);
            mma_init(tmp1[0], tmp1[1], tmp1[2], tmp1[3], a0, a1, a2, a3, b2, b3);
        } else {
            mma_acc(tmp0[0], tmp0[1], tmp0[2], tmp0[3], a0, a1, a2, a3, b0, b1);
            mma_acc(tmp1[0], tmp1[1], tmp1[2], tmp1[3], a0, a1, a2, a3, b2, b3);
        }
        ldA(a0, a1, a2, a3, aaddr + 32);
        ldB(b0, b1, b2, b3, baddr + 32);
        mma_acc(tmp0[0], tmp0[1], tmp0[2], tmp0[3], a0, a1, a2, a3, b0, b1);
        mma_acc(tmp1[0], tmp1[1], tmp1[2], tmp1[3], a0, a1, a2, a3, b2, b3);
        ldA(a0, a1, a2, a3, aaddr + 64);
        ldB(b0, b1, b2, b3, baddr + 64);
        mma_acc(tmp0[0], tmp0[1], tmp0[2], tmp0[3], a0, a1, a2, a3, b0, b1);
        mma_acc(tmp1[0], tmp1[1], tmp1[2], tmp1[3], a0, a1, a2, a3, b2, b3);
        ldA(a0, a1, a2, a3, aaddr + 96);
        ldB(b0, b1, b2, b3, baddr + 96);
        mma_acc(tmp0[0], tmp0[1], tmp0[2], tmp0[3], a0, a1, a2, a3, b0, b1);
        mma_acc(tmp1[0], tmp1[1], tmp1[2], tmp1[3], a0, a1, a2, a3, b2, b3);
    };
    // fold the fp32 group scale into the final accumulators (once per 128-k group)
    auto fold = [&](int g) {
        const float2 s0 = *(const float2*)&ss[g][scol];      // columns scol, scol+1
        const float2 s1 = *(const float2*)&ss[g][scol + 8];  // columns scol+8, scol+9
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
    q0 = xp0[0];
    q1 = xp1[0];
    pw0 = pwp[0];

#pragma unroll 1
    for (int g = 0; g < NG - 1; ++g) {
        // even chunk: first half of the scale group
        __syncthreads();  // previous chunk's compute finished reading sAB
        publish();
        __syncthreads();  // tile visible to the whole block
        fetch();          // chunk 2g+1, latency hidden by the 8 mma below
        steps(true);
        // odd chunk: second half of the group + the fp32 scale fold
        __syncthreads();
        publish();
        __syncthreads();
        fetch();  // chunk 2g+2
        steps(false);
        fold(g);
    }
    // last group: its final chunk has nothing left to fetch (peeled, so no clamp in the loop)
    __syncthreads();
    publish();
    __syncthreads();
    fetch();
    steps(true);
    __syncthreads();
    publish();
    __syncthreads();
    steps(false);
    fold(NG - 1);

    // --- epilogue: fp32 partials of this k half, 4 x STG.64 (8 B per lane) ---
    const int r = arow + gid;
    float* p0 = &g_part[hp][tile][r][scol];
    float* p1 = &g_part[hp][tile][r + 8][scol];
    *(float2*)(p0) = make_float2(acc0[0], acc0[1]);
    *(float2*)(p1) = make_float2(acc0[2], acc0[3]);
    *(float2*)(p0 + 8) = make_float2(acc1[0], acc1[1]);
    *(float2*)(p1 + 8) = make_float2(acc1[2], acc1[3]);
}

// Combines the two k halves: one fp32 add per output, one rounding, coalesced 4 B reads and
// 64 B half stores per warp. Grid = 4 * n/32 blocks (16 rows x 32 columns each).
__global__ void __launch_bounds__(w4k::NT) w4a16_reduce_kernel(__half* __restrict__ y, int m, int n) {
    using namespace w4k;
    const int tile = blockIdx.x >> 2;
    const int rg = blockIdx.x & 3;  // 16-row group
    const int col0 = tile * BN;
    const int c = threadIdx.x & 31;
    const int r = 16 * rg + (threadIdx.x >> 5);  // first row of this thread
    const float* p0 = &g_part[0][tile][r][c];
    const float* p1 = &g_part[1][tile][r][c];
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int row = r + 8 * it;
        if (row < m)
            y[(std::size_t)row * n + col0 + c] = __float2half_rn(p0[8 * BN * it] + p1[8 * BN * it]);
    }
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
    if (m > 0 && m <= w4k::BM && (n % w4k::BN) == 0 && (k % 256) == 0 && k >= 256 && (k >> 8) < w4k::SGR &&
        (n / w4k::BN) <= w4k::NTILE) {
        // 5 blocks/SM only fit with the full shared-memory carveout; set once.
        static bool carveout_set = false;
        if (!carveout_set) {
            cudaFuncSetAttribute(w4a16_gemm_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            carveout_set = true;
        }
        w4a16_gemm_kernel<<<2 * (n / w4k::BN), w4k::NT, 0, stream>>>(x, packed_w, packed_s, y, m, n, k);
        w4a16_reduce_kernel<<<4 * (n / w4k::BN), w4k::NT, 0, stream>>>(y, m, n);
    } else {
        const dim3 grid((n + 255) / 256, m);
        w4a16_gemm_fallback_kernel<<<grid, 256, 0, stream>>>(x, packed_w, packed_s, y, n, k);
    }
}
