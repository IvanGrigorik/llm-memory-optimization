// W4A16 GEMM (4-bit weights, FP16 activations, FP16 output) on FP16 tensor cores.
// Round 5: k is split INSIDE the block. 512 threads = 16 warps = two independent 8-warp
// halves; half hp owns k in [hp*k/2, (hp+1)*k/2) and covers the whole 64 x 32 tile, so the
// warp count doubles (2752 -> 5504) with zero extra DRAM traffic. The halves are separated by
// named barriers (bar.sync 1 / 2, 256 threads each) instead of __syncthreads(), x is staged
// with cp.async.cg (no registers, no LDG+STS pair), the weights keep a one-chunk-ahead
// register prefetch. Half 1 parks its partials in red[][] which aliases sA after the k loop;
// half 0 adds them and does the single __float2half_rn per output.
// 29.8 KB/block and __launch_bounds__(512,2) -> 2 blocks/SM = 1024 threads = 32 warps/SM
// (round 4 achieved only 18 warps/SM, capped by the 344-block grid).
// Numerics unchanged from rounds 2-4: sB holds the exact integer (q-8) in FP16, tmp[]
// accumulates one 128-k group in fp32, acc += tmp*scale in fp32, one final rounding.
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
constexpr int BM = 64;    // rows per block (whole m)
constexpr int BN = 32;    // columns per block
constexpr int KC = 64;    // k per stage (half a scale group)
constexpr int NH = 2;     // k halves per block
constexpr int HT = 256;   // threads per half (8 warps)
constexpr int NT = NH * HT;
constexpr int SAP = 72;   // sA row stride in halves (KC + 8 pad, 16 B aligned)
constexpr int SBP = 72;   // sB row stride in halves
constexpr int SGP = 33;   // ss row stride in halves (odd -> scale reads conflict free)
constexpr int RBP = 33;   // red row stride in floats
}  // namespace w4k

__device__ __forceinline__ void w4_bar(int id, int cnt) {
    asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(cnt) : "memory");
}
__device__ __forceinline__ void w4_cpasync16(unsigned int dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}

// ---------------------------------------------------------------------------
// Fast path: grid = n/32, block = 512 threads (16 warps = two k halves).
//   block tile = all 64 rows x 32 columns, k staged in chunks of KC = 64
//   half hp: k in [hp*k/2, (hp+1)*k/2); warp w of the half: rows 16*(w&3)..+15,
//   block-local columns 16*(w>>2) + {0..7, 8..15} (two n-tiles), lane: gid = lane>>2, tig = lane&3
// Shared: sA[2][64][72] fp16 x tile, sB[2][32][72] fp16 integer weights (q-8), ss[32][33] scales.
// Row stride 72 halves = 144 B = 36 words, so bank = 4*row + ... is conflict free for both
// ldmatrix phases and for both staging stores. red[64][33] fp32 aliases sA[0] after the k loop.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(w4k::NT, 2) w4a16_gemm_kernel(const __half* __restrict__ x,
                                                               const unsigned int* __restrict__ packed_w,
                                                               const __half* __restrict__ packed_s,
                                                               __half* __restrict__ y, int m, int n, int k) {
    using namespace w4k;
    __shared__ __align__(16) __half sA[NH][BM][SAP];  // [half][row][kk]  x tile
    __shared__ __align__(16) __half sB[NH][BN][SBP];  // [half][col][kk]  integer weights (q - 8)
    __shared__ __half ss[BN][SGP];                    // [col][k/128] raw scales

    const int col0 = blockIdx.x * BN;
    if (col0 >= n) return;

    const int t = threadIdx.x;
    const int lane = t & 31;
    const int wrp = t >> 5;
    const int hp = wrp >> 3;  // k half (0 or 1)
    const int w = wrp & 7;    // warp inside the half
    const int tl = t & (HT - 1);
    const int gid = lane >> 2;
    const int tig = lane & 3;

    const int ngrp = k >> 7;    // scale groups along k
    const int kwords = k >> 3;  // words per column
    const int KH = k >> 1;      // k per half
    const int NC = KH / KC;     // chunks per half (even)
    const int NG = NC >> 1;     // scale groups per half

    // per-column scales: staged once per block (coalesced: consecutive idx = consecutive memory)
    for (int idx = t; idx < BN * ngrp; idx += NT) {
        const int col = idx / ngrp;
        const int g = idx - col * ngrp;
        ss[col][g] = packed_s[(std::size_t)(col0 + col) * ngrp + g];
    }

    // staging inside a half: thread tl copies 32 contiguous bytes of the x tile (one 16 B
    // cp.async plus a second one 16 B further, same row) and exactly one weight word.
    const int xrow = tl >> 2;        // 0..63
    const int xpart = 2 * (tl & 3);  // 0,2,4,6 -> 16 B parts inside the 64-half chunk
    const int wcol = tl & 31;        // block-local column
    const int wq = tl >> 5;          // word inside the 64-weight chunk (0..7)

    const int srow = xrow < m ? xrow : 0;  // rows >= m are never stored, any valid address works
    const __half* xp0 = x + (std::size_t)srow * k + (std::size_t)hp * KH + xpart * 8;
    const unsigned int sa0 = (unsigned int)__cvta_generic_to_shared(&sA[hp][xrow][xpart * 8]);
    const unsigned int* wptr =
        packed_w + (std::size_t)(col0 + wcol) * kwords + (((std::size_t)hp * KH) >> 3) + wq;

    const int arow = 16 * (w & 3);    // first row of this warp's 16-row m-tile
    const int nbase = 16 * (w >> 2);  // first block-local column of this warp (two n-tiles)
    const int scol = nbase + 2 * tig; // first column of this lane's accumulator pair

    // ldmatrix A: matrices 0/1 = rows arow+0..7 / +8..15 at k, matrices 2/3 the same at k+8
    const int lrow = arow + (lane & 7) + 8 * ((lane >> 3) & 1);
    const int lcol = 8 * (lane >> 4);
    const unsigned int aaddr = (unsigned int)__cvta_generic_to_shared(&sA[hp][lrow][lcol]);
    // ldmatrix B: matrices 0/1 = columns nbase+0..7 / nbase+8..15 at k, 2/3 the same at k+8
    const int brr = nbase + (lane & 7) + 8 * ((lane >> 3) & 1);
    const unsigned int baddr = (unsigned int)__cvta_generic_to_shared(&sB[hp][brr][lcol]);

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

    unsigned int fa[2][4];  // A fragment, double buffered
    unsigned int fb[2][4];  // B fragments of both n-tiles (0,1 = tile 0; 2,3 = tile 1), double buffered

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

    unsigned int pw = wptr[0];  // weight word prefetch, one chunk ahead

    // one k chunk: half-local barrier, x via cp.async, weights dequantized from the prefetch
    auto chunk = [&](bool prefetch, bool first) {
        w4_bar(hp + 1, HT);  // previous chunk's compute is done reading sA/sB
        w4_cpasync16(sa0, xp0);
        w4_cpasync16(sa0 + 16, xp0 + 8);
        asm volatile("cp.async.commit_group;" ::: "memory");
        const unsigned int wv = pw;
        if (prefetch) pw = wptr[8];
        *(uint4*)&sB[hp][wcol][8 * wq] = deq(wv);
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        w4_bar(hp + 1, HT);  // x tile and weights visible to the whole half
        loadfrag(0, 0);
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            if (st + 1 < 4) loadfrag((st + 1) & 1, st + 1);
            const int b = st & 1;
            if (st == 0 && first) {  // only the first chunk of a 128-k group zeroes tmp
                mma_init(0, b);
                mma_init(1, b);
            } else {
                mma_acc(0, b);
                mma_acc(1, b);
            }
        }
        xp0 += KC;
        wptr += 8;
    };

    __syncthreads();  // ss written by both halves

#pragma unroll 1
    for (int g = 0; g < NG; ++g) {
        chunk(true, true);       // first half of the scale group: inits tmp, prefetches next
        chunk(g + 1 < NG, false);  // second half completes the group (tmp keeps accumulating)
        // --- fold the group's scale into the final accumulators (fp32) ---
        const int gg = hp * NG + g;
        const float s00 = __half2float(ss[scol][gg]);
        const float s01 = __half2float(ss[scol + 1][gg]);
        const float s10 = __half2float(ss[scol + 8][gg]);
        const float s11 = __half2float(ss[scol + 9][gg]);
        acc[0][0] = fmaf(tmp[0][0], s00, acc[0][0]);
        acc[0][1] = fmaf(tmp[0][1], s01, acc[0][1]);
        acc[0][2] = fmaf(tmp[0][2], s00, acc[0][2]);
        acc[0][3] = fmaf(tmp[0][3], s01, acc[0][3]);
        acc[1][0] = fmaf(tmp[1][0], s10, acc[1][0]);
        acc[1][1] = fmaf(tmp[1][1], s11, acc[1][1]);
        acc[1][2] = fmaf(tmp[1][2], s10, acc[1][2]);
        acc[1][3] = fmaf(tmp[1][3], s11, acc[1][3]);
    }

    // --- combine the two k halves in shared memory (sA is dead from here on) ---
    __syncthreads();
    float(*red)[RBP] = reinterpret_cast<float(*)[RBP]>(&sA[0][0][0]);
    const int r = arow + gid;
    if (hp == 1) {
        red[r][scol] = acc[0][0];
        red[r][scol + 1] = acc[0][1];
        red[r + 8][scol] = acc[0][2];
        red[r + 8][scol + 1] = acc[0][3];
        red[r][scol + 8] = acc[1][0];
        red[r][scol + 9] = acc[1][1];
        red[r + 8][scol + 8] = acc[1][2];
        red[r + 8][scol + 9] = acc[1][3];
    }
    __syncthreads();

    // --- epilogue: one fp16 rounding per output, 4 B stores ---
    if (hp == 0) {
        const int cbase = col0 + scol;
        if (r < m) {
            *(__half2*)(y + (std::size_t)r * n + cbase) =
                __floats2half2_rn(acc[0][0] + red[r][scol], acc[0][1] + red[r][scol + 1]);
            *(__half2*)(y + (std::size_t)r * n + cbase + 8) =
                __floats2half2_rn(acc[1][0] + red[r][scol + 8], acc[1][1] + red[r][scol + 9]);
        }
        if (r + 8 < m) {
            *(__half2*)(y + (std::size_t)(r + 8) * n + cbase) =
                __floats2half2_rn(acc[0][2] + red[r + 8][scol], acc[0][3] + red[r + 8][scol + 1]);
            *(__half2*)(y + (std::size_t)(r + 8) * n + cbase + 8) =
                __floats2half2_rn(acc[1][2] + red[r + 8][scol + 8], acc[1][3] + red[r + 8][scol + 9]);
        }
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
    if (m > 0 && m <= w4k::BM && (n % w4k::BN) == 0 && (k % 256) == 0 && k >= 256 && (k / W4_GROUP) <= w4k::SGP) {
        // 3 blocks/SM (89 KB of shared) only fit with the full shared-memory carveout; set once.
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
