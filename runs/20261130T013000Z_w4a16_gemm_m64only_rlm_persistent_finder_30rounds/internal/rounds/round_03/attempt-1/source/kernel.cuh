// W4A16 GEMM (4-bit weights, FP16 activations, FP16 output) on FP16 tensor cores.
// Round 3: doubled occupancy (512 threads, one n-tile per warp), KC = 128 = one scale group,
// ldmatrix for the A fragment, and a double-buffered fragment pipeline inside the chunk.
// Numerics unchanged from round 2: shared holds the exact integer (q-8) in FP16, tmp[] holds one
// 128-k group in fp32, acc += tmp*scale in fp32, one __float2half_rn per output.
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
// Fast path: grid = n/32, block = 512 threads (16 warps).
//   block tile = all 64 rows x 32 columns, k staged in chunks of KC = 128 (= one scale group)
//   warp w: rows 16*(w&3)..+15, block-local columns 8*(w>>2)..+7  (one n-tile per warp)
//   lane: gid = lane>>2 (0..7), tig = lane&3 (0..3)
// Shared: sA[64][136] fp16 x tile, sB[32][136] fp16 integer weights (q-8), ss[32][33] scales.
// Row stride 136 halves = 272 B = 17*16 B, so bank = 4*row + word is conflict free for the
// ldmatrix phases, the B LDS pairs and both staging stores. 28.2 KB/block -> 2 blocks/SM.
// ---------------------------------------------------------------------------
namespace w4k {
constexpr int BM = 64;     // rows per block (whole m)
constexpr int BN = 32;     // columns per block
constexpr int KC = 128;    // k per stage = one scale group
constexpr int NT = 512;    // threads per block
constexpr int SAP = 136;   // sA row stride in halves (KC + 8 pad, 16 B aligned)
constexpr int SBP = 136;   // sB row stride in halves
constexpr int SGP = 33;    // ss row stride in halves (odd -> scale reads conflict free)
}  // namespace w4k

__global__ void __launch_bounds__(w4k::NT, 2) w4a16_gemm_kernel(const __half* __restrict__ x,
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

    // staging assignment: 2 x 16 B of x + 1 word of weights per thread and chunk.
    // 16 consecutive lanes cover one full 128-half row segment; 16 consecutive lanes also
    // cover the 16 words of one column, so both reads are full 32 B sectors.
    const int xrow = t >> 4;   // 0..31 (second vector goes to xrow + 32)
    const int xpart = t & 15;  // 16 B part inside the 128-half chunk
    const int wcol = t >> 4;   // 0..31 block-local column
    const int wq = t & 15;     // 0..15 word inside the 128-weight chunk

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
    const int nbase = 8 * (wrp >> 2);   // first block-local column of this warp (one n-tile)
    const int scol = nbase + 2 * tig;   // first column of this lane's accumulator pair
    const int bcol = nbase + gid;       // B-fragment column for this lane

    // ldmatrix A address: matrix 0/1 = rows arow+0..7 / arow+8..15 at k, matrix 2/3 the same at k+8
    const int lrow = arow + (lane & 7) + 8 * ((lane >> 3) & 1);
    const int lcol = 8 * (lane >> 4);
    const unsigned int aaddr = (unsigned int)__cvta_generic_to_shared(&sA[lrow][lcol]);

    unsigned int fa[2][4];  // A fragments, double buffered
    unsigned int fb[2][2];  // B fragments, double buffered

    auto loadfrag = [&](int buf, int kb) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(fa[buf][0]), "=r"(fa[buf][1]), "=r"(fa[buf][2]), "=r"(fa[buf][3])
                     : "r"(aaddr + (unsigned int)(2 * kb)));
        fb[buf][0] = *(const unsigned int*)&sB[bcol][kb + 2 * tig];
        fb[buf][1] = *(const unsigned int*)&sB[bcol][kb + 2 * tig + 8];
    };

    float acc[4];  // scaled, final
    float tmp[4];  // one 128-k scale group
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        acc[i] = 0.f;
        tmp[i] = 0.f;
    }

    fetch(0);

#pragma unroll 1
    for (int kc = 0; kc < NC; ++kc) {
        const int k0 = kc * KC;
        __syncthreads();
        // --- publish the prefetched chunk ---
        *(uint4*)&sA[xrow][xpart * 8] = px[0];
        *(uint4*)&sA[xrow + 32][xpart * 8] = px[1];
        {
            unsigned int o[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                // (q - 8) is a small integer: exact in FP16, so the dequantization stays exact
                const float f0 = (float)((int)((pw >> (8 * p)) & 15u) - 8);
                const float f1 = (float)((int)((pw >> (8 * p + 4)) & 15u) - 8);
                union { __half2 h; unsigned int u; } cv;
                cv.h = __floats2half2_rn(f0, f1);
                o[p] = cv.u;
            }
            *(uint4*)&sB[wcol][8 * wq] = make_uint4(o[0], o[1], o[2], o[3]);
        }
        __syncthreads();
        // --- next chunk's global loads; the 8 mma below cover their latency ---
        if (kc + 1 < NC) fetch(k0 + KC);
        // --- 8 k16 steps, fragments double buffered so the mma never waits on shared ---
        loadfrag(0, 0);
#pragma unroll
        for (int st = 0; st < 8; ++st) {
            if (st + 1 < 8) loadfrag((st + 1) & 1, 16 * (st + 1));
            const int b = st & 1;
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(tmp[0]), "+f"(tmp[1]), "+f"(tmp[2]), "+f"(tmp[3])
                : "r"(fa[b][0]), "r"(fa[b][1]), "r"(fa[b][2]), "r"(fa[b][3]), "r"(fb[b][0]), "r"(fb[b][1]));
        }
        // --- chunk == one 128-k scale group: fold the scale into the final accumulators ---
        const float s0 = __half2float(ss[scol][kc]);
        const float s1 = __half2float(ss[scol + 1][kc]);
        acc[0] = fmaf(tmp[0], s0, acc[0]);
        acc[1] = fmaf(tmp[1], s1, acc[1]);
        acc[2] = fmaf(tmp[2], s0, acc[2]);
        acc[3] = fmaf(tmp[3], s1, acc[3]);
#pragma unroll
        for (int i = 0; i < 4; ++i) tmp[i] = 0.f;
    }

    // --- epilogue: one fp16 rounding per output, 4 B stores ---
    const int cbase = col0 + scol;
    const int r = arow + gid;
    if (r < m) *(__half2*)(y + (std::size_t)r * n + cbase) = __floats2half2_rn(acc[0], acc[1]);
    if (r + 8 < m)
        *(__half2*)(y + (std::size_t)(r + 8) * n + cbase) = __floats2half2_rn(acc[2], acc[3]);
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
        w4a16_gemm_kernel<<<n / w4k::BN, w4k::NT, 0, stream>>>(x, packed_w, packed_s, y, m, n, k);
    } else {
        const dim3 grid((n + 255) / 256, m);
        w4a16_gemm_fallback_kernel<<<grid, 256, 0, stream>>>(x, packed_w, packed_s, y, n, k);
    }
}
