
// W4A16 GEMM (4-bit weights, FP16 activations, FP16 output) on FP16 tensor cores.
// Round 2: replaced the fp32 FFMA inner loop with mma.sync.m16n8k16 and fp32 accumulators.
// Exactness is preserved: shared memory holds the raw nibble value (q - 8) as FP16 (exact,
// |q-8| <= 8), and the per-128-k scale is applied to the group accumulator in fp32 once
// every 128 k, exactly like the dequantize-then-accumulate reference. No weight rounding.
// Only this file is editable.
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
//   block tile = all 64 rows x 32 columns, k staged in chunks of KC = 64
//   warp w: rows 16*(w&3)..+15, block-local columns 16*(w>>2) + 8*nt + (0..7), nt = 0,1
//   lane: gid = lane>>2 (0..7), tig = lane&3 (0..3)
// Shared: sA[64][72] fp16 x tile, sB[32][72] fp16 integer weights (q-8), ss[32][33] scales.
// Row stride 72 halves = 36 words == 4 (mod 32), so every shared access below is conflict
// free: bank = 4*gid + tig over the 32 lanes. KC = 64 is half a scale group, so the group
// accumulator is scaled into the final one every other chunk.
// ---------------------------------------------------------------------------
namespace w4k {
constexpr int BM = 64;    // rows per block (whole m)
constexpr int BN = 32;    // columns per block
constexpr int KC = 64;    // k per stage
constexpr int NT = 256;   // threads per block
constexpr int SAP = 72;   // sA row stride in halves (16 B aligned, KC + 8 pad)
constexpr int SBP = 72;   // sB row stride in halves
constexpr int SGP = 33;   // ss row stride in halves (odd -> scale reads conflict free)
}  // namespace w4k

__global__ void __launch_bounds__(w4k::NT) w4a16_gemm_kernel(const __half* __restrict__ x,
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

    // per-column scales: staged once per block, so the k loop never issues a
    // 2-byte strided global read (coalesced here: consecutive idx = consecutive memory)
    for (int idx = t; idx < BN * ngrp; idx += NT) {
        const int col = idx / ngrp;
        const int g = idx - col * ngrp;
        ss[col][g] = packed_s[(std::size_t)(col0 + col) * ngrp + g];
    }

    // staging assignment (fixed): 2 x 16 B of x + 1 word of weights per thread and stage.
    // Warp `wrp` owns block-local columns 4*wrp .. 4*wrp+3 and word (lane&7) of them,
    // so a warp's weight read is 4 full 32 B sectors instead of 32 scattered ones.
    const int xrow = t >> 3;                 // 0..31 (second vector goes to xrow + 32)
    const int xpart = t & 7;                 // 8 consecutive lanes cover one 64-half row segment
    const int wcol = 4 * wrp + (lane >> 3);  // 0..31
    const int wq = lane & 7;                 // 0..7 word inside the 8-word chunk

    uint4 px[2];
    unsigned int pw;

    auto fetch = [&](int k0) {
        if (xrow < m) {
            px[0] = *(const uint4*)(x + (std::size_t)xrow * k + k0 + xpart * 8);
        } else {
            px[0] = make_uint4(0u, 0u, 0u, 0u);
        }
        if (xrow + 32 < m) {
            px[1] = *(const uint4*)(x + (std::size_t)(xrow + 32) * k + k0 + xpart * 8);
        } else {
            px[1] = make_uint4(0u, 0u, 0u, 0u);
        }
        pw = packed_w[(std::size_t)(col0 + wcol) * kwords + (k0 >> 3) + wq];
    };

    const int arow = 16 * (wrp & 3);    // first row of this warp's 16-row m-tile
    const int nbase = 16 * (wrp >> 2);  // first block-local column of this warp
    const int scol = nbase + 2 * tig;   // first column of this lane's accumulator pair

    float acc[2][4];  // scaled, final
    float tmp[2][4];  // one 128-k scale group
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[nt][i] = 0.f;
            tmp[nt][i] = 0.f;
        }

    fetch(0);

#pragma unroll 1
    for (int kc = 0; kc < NC; ++kc) {
        const int k0 = kc * KC;
        __syncthreads();
        // --- publish the prefetched stage ---
        *(uint4*)&sA[xrow][xpart * 8] = px[0];
        *(uint4*)&sA[xrow + 32][xpart * 8] = px[1];
        {
            unsigned int o[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                // (q - 8) is a small integer: exact in FP16, so the dequantization stays exact
                const float f0 = (float)((int)((pw >> (8 * p)) & 15u) - 8);
                const float f1 = (float)((int)((pw >> (8 * p + 4)) & 15u) - 8);
                o[p] = (unsigned int)__half_as_ushort(__float2half_rn(f0)) |
                       ((unsigned int)__half_as_ushort(__float2half_rn(f1)) << 16);
            }
            *(uint4*)&sB[wcol][8 * wq] = make_uint4(o[0], o[1], o[2], o[3]);
        }
        __syncthreads();
        // --- next stage's global loads; the 8 mma below cover their latency ---
        if (kc + 1 < NC) fetch(k0 + KC);
        // --- 4 k16 steps ---
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            const int kb = st * 16;
            const unsigned int a0 = *(const unsigned int*)&sA[arow + gid][kb + 2 * tig];
            const unsigned int a1 = *(const unsigned int*)&sA[arow + gid + 8][kb + 2 * tig];
            const unsigned int a2 = *(const unsigned int*)&sA[arow + gid][kb + 2 * tig + 8];
            const unsigned int a3 = *(const unsigned int*)&sA[arow + gid + 8][kb + 2 * tig + 8];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int lc = nbase + 8 * nt + gid;
                const unsigned int b0 = *(const unsigned int*)&sB[lc][kb + 2 * tig];
                const unsigned int b1 = *(const unsigned int*)&sB[lc][kb + 2 * tig + 8];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(tmp[nt][0]), "+f"(tmp[nt][1]), "+f"(tmp[nt][2]), "+f"(tmp[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        // --- every 128 k: fold the group scale into the final accumulators (exact dequant) ---
        if (kc & 1) {
            const int g = kc >> 1;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int c = scol + 8 * nt;
                const float s0 = __half2float(ss[c][g]);
                const float s1 = __half2float(ss[c + 1][g]);
                acc[nt][0] = fmaf(tmp[nt][0], s0, acc[nt][0]);
                acc[nt][1] = fmaf(tmp[nt][1], s1, acc[nt][1]);
                acc[nt][2] = fmaf(tmp[nt][2], s0, acc[nt][2]);
                acc[nt][3] = fmaf(tmp[nt][3], s1, acc[nt][3]);
                tmp[nt][0] = 0.f;
                tmp[nt][1] = 0.f;
                tmp[nt][2] = 0.f;
                tmp[nt][3] = 0.f;
            }
        }
    }

    // --- epilogue: one fp16 rounding per output, 4 B stores ---
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int cbase = col0 + scol + 8 * nt;
        const int r = arow + gid;
        if (r < m) *(__half2*)(y + (std::size_t)r * n + cbase) = __floats2half2_rn(acc[nt][0], acc[nt][1]);
        if (r + 8 < m)
            *(__half2*)(y + (std::size_t)(r + 8) * n + cbase) = __floats2half2_rn(acc[nt][2], acc[nt][3]);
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
    if (m > 0 && m <= w4k::BM && (n % w4k::BN) == 0 && (k % W4_GROUP) == 0 && (k % w4k::KC) == 0 &&
        k >= 2 * w4k::KC && (k / W4_GROUP) <= w4k::SGP) {
        w4a16_gemm_kernel<<<n / w4k::BN, w4k::NT, 0, stream>>>(x, packed_w, packed_s, y, m, n, k);
    } else {
        const dim3 grid((n + 255) / 256, m);
        w4a16_gemm_fallback_kernel<<<grid, 256, 0, stream>>>(x, packed_w, packed_s, y, n, k);
    }
}
