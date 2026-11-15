#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

// Round 8 -- round 6's 128x256 / BK=32 / 4-stage cp.async pipeline with 8 warps of
// 64x64, rescheduled for the Exposed-load-latency strategy:
//  * every stage is staged as TWO cp.async commit groups (its two k16 halves). The
//    consumer waits only for half 0 (wait_group 5) before the first 32-mma burst and
//    for half 1 (wait_group 6) underneath that burst, so the exposed wait per stage is
//    one half-stage instead of a whole stage and half 1's loads overlap mma issue.
//  * the copy work is rebalanced so each thread issues exactly 3 copies per half
//    (1 A chunk + 2 B rows), branch free: A half 0 is row = tid>>1, chunk = tid&1;
//    A half 1 is the same row at chunk + 2; B half 0 is rows bR, bR+8 and half 1 the
//    rows bR+16, bR+24.
//  * tile, XOR swizzles, 16x8 supertile rasterization and the st.global.cs epilogue are
//    unchanged from round 6.
namespace gemm_opt {
constexpr int M = 16384, N = 16384, K = 16384;
constexpr int BM = 128, BN = 256, BK = 32;
constexpr int THREADS = 256;     // 8 warps, 2 x 4 warp grid
constexpr int STAGES = 4;        // 4 x 24 KB = 96 KB
constexpr int WM = 64, WN = 64;  // per-warp C tile
constexpr int A_STAGE = BM * BK;   // 4096 halfs = 8 KB
constexpr int B_STAGE = BK * BN;   // 8192 halfs = 16 KB
constexpr int SMEM_BYTES = STAGES * (A_STAGE + B_STAGE) * (int)sizeof(__half);
constexpr int NUM_K = K / BK;
constexpr int NUM_M = M / BM, NUM_N = N / BN;
constexpr int SUP_M = 16, SUP_N = 8;              // C tiles per L2 supertile
constexpr int SUPER = SUP_M * SUP_N;              // 128 blocks ~ one wave
constexpr int NUM_SUP_N = NUM_N / SUP_N;
constexpr int A_ROW_B = 16 * BK * 2;    // bytes between the m16 tiles of A
constexpr int B_HALF_B = 16 * BN * 2;   // bytes between the two k16 halves of B
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "shape must tile exactly");
static_assert(NUM_M % SUP_M == 0 && NUM_N % SUP_N == 0, "supertiles must divide the grid");
static_assert(SMEM_BYTES <= 101376, "must fit the opt-in shared limit");
static_assert(2 * WM == BM && 4 * WN == BN, "warp grid must cover the block tile");
}  // namespace gemm_opt

__device__ __forceinline__ void cp_async16(unsigned dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int NG>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(NG)); }

__device__ __forceinline__ void ldm_x4(unsigned* r, unsigned s) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}
__device__ __forceinline__ void ldm_x4t(unsigned* r, unsigned s) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}
__device__ __forceinline__ void mma16816(float* d, const unsigned* a, const unsigned* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void st_cs2(float* p, float x, float y) {
    asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};\n" ::"l"(p), "f"(x), "f"(y));
}

// First commit group of a BK=32 stage: k16 half 0 (A chunks 0/1, B rows 0..15).
__device__ __forceinline__ void issue_half0(const __half* __restrict__ pA,
                                            const __half* __restrict__ pB0,
                                            const __half* __restrict__ pB1, unsigned sA,
                                            unsigned sB0, unsigned sB1, int k0) {
    using namespace gemm_opt;
    const std::size_t kb = (std::size_t)k0 * N;
    cp_async16(sA, pA + k0);
    cp_async16(sB0, pB0 + kb);
    cp_async16(sB1, pB1 + kb);
}

// Second commit group of the same stage: k16 half 1 (A chunks 2/3, B rows 16..31).
__device__ __forceinline__ void issue_half1(const __half* __restrict__ pA,
                                            const __half* __restrict__ pB2,
                                            const __half* __restrict__ pB3, unsigned sA,
                                            unsigned sB2, unsigned sB3, int k0) {
    using namespace gemm_opt;
    const std::size_t kb = (std::size_t)k0 * N;
    cp_async16(sA, pA + k0);
    cp_async16(sB2, pB2 + kb);
    cp_async16(sB3, pB3 + kb);
}

__global__ void __launch_bounds__(gemm_opt::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gemm_opt;
    extern __shared__ __align__(16) char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);
    __half* Bs = As + STAGES * A_STAGE;
    const unsigned smA = (unsigned)__cvta_generic_to_shared(As);
    const unsigned smB = (unsigned)__cvta_generic_to_shared(Bs);

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp >> 2;   // 0..1 -> A rows (64 each)
    const int wn = warp & 3;    // 0..3 -> B cols (64 each)
    const int lq = lane >> 2;
    const int lr = lane & 3;
    const int hh = lane >> 4;
    const int rs = (lane >> 3) & 1;
    const int swzA = (lane >> 1) & 3;   // == (A row >> 1) & 3 for this lane
    const int swzB = lane & 7;          // == (B row) & 7 for this lane

    // 2-D supertile rasterization: 16x8 C tiles = 128 blocks ~ one wave, so a
    // supertile's A panel stays hot in L2 while its B columns stream through.
    const int pid = blockIdx.x;
    const int sid = pid / SUPER;
    const int off = pid - sid * SUPER;
    const int gm = sid / NUM_SUP_N;
    const int gn = sid - gm * NUM_SUP_N;
    const int bm = (gm * SUP_M + (off % SUP_M)) * BM;
    const int bn = (gn * SUP_N + (off / SUP_M)) * BN;
    const __half* Abase = A + (std::size_t)bm * K;
    const __half* Bbase = B + bn;

    // Producer constants: one A chunk per k16 half, two B rows per half.
    const int aRow = tid >> 1;              // 0..127
    const int aC = tid & 1;                 // chunk of half 0; aC + 2 -> half 1
    const __half* pA0 = Abase + (std::size_t)aRow * K + (aC << 3);
    const __half* pA1 = Abase + (std::size_t)aRow * K + ((aC + 2) << 3);
    const int swA = (aRow >> 1) & 3;
    const unsigned sA0 = smA + (unsigned)((aRow * BK + ((aC ^ swA) << 3)) * 2);
    const unsigned sA1 = smA + (unsigned)((aRow * BK + (((aC + 2) ^ swA) << 3)) * 2);
    // B is 32 rows x 32 chunks = 1024 chunks, 4 per thread (rows bR + 8*it).
    const int bR = tid >> 5, bC = tid & 31;
    const int bR1 = bR + 8, bR2 = bR + 16, bR3 = bR + 24;
    const __half* pB0 = Bbase + (std::size_t)bR * N + (bC << 3);
    const __half* pB1 = Bbase + (std::size_t)bR1 * N + (bC << 3);
    const __half* pB2 = Bbase + (std::size_t)bR2 * N + (bC << 3);
    const __half* pB3 = Bbase + (std::size_t)bR3 * N + (bC << 3);
    const unsigned sB0 = smB + (unsigned)((bR * BN + ((bC ^ (bR & 7)) << 3)) * 2);
    const unsigned sB1 = smB + (unsigned)((bR1 * BN + ((bC ^ (bR1 & 7)) << 3)) * 2);
    const unsigned sB2 = smB + (unsigned)((bR2 * BN + ((bC ^ (bR2 & 7)) << 3)) * 2);
    const unsigned sB3 = smB + (unsigned)((bR3 * BN + ((bC ^ (bR3 & 7)) << 3)) * 2);

    // Consumer (ldmatrix) byte offsets for this lane.
    const unsigned aLane = (unsigned)((wm * WM + (lane & 7) + rs * 8) * (BK * 2));
    const unsigned bLane = (unsigned)(((lane & 7) + rs * 8) * (BN * 2));
    const unsigned xa0 = (unsigned)((hh ^ swzA) << 4);
    const unsigned xa1 = (unsigned)(((2 + hh) ^ swzA) << 4);
    unsigned xb[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) xb[j] = (unsigned)(((wn * 8 + 2 * j + hh) ^ swzB) << 4);

    float acc[4][8][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int t = 0; t < 4; ++t) acc[i][j][t] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        const unsigned aoff = (unsigned)s * (A_STAGE * 2);
        const unsigned boff = (unsigned)s * (B_STAGE * 2);
        issue_half0(pA0, pB0, pB1, sA0 + aoff, sB0 + boff, sB1 + boff, s * BK);
        cp_commit();
        issue_half1(pA1, pB2, pB3, sA1 + aoff, sB2 + boff, sB3 + boff, s * BK);
        cp_commit();
    }

    int buf = 0;
    for (int k = 0; k < NUM_K; ++k) {
        cp_wait<5>();   // k16 half 0 of stage k landed; beta_k .. alpha_{k+2} pending
        __syncthreads();  // half 0 visible; every warp done with stage k-1

        // Issue stage k+STAGES-1 first: its buffer (k-1) was freed by the barrier, so
        // the copies overlap the whole mma burst instead of trailing it.
        int nb = buf + STAGES - 1;
        if (nb >= STAGES) nb -= STAGES;
        const int nk = k + STAGES - 1;
        const unsigned naoff = (unsigned)nb * (A_STAGE * 2);
        const unsigned nboff = (unsigned)nb * (B_STAGE * 2);
        if (nk < NUM_K) {
            issue_half0(pA0, pB0, pB1, sA0 + naoff, sB0 + nboff, sB1 + nboff, nk * BK);
        }
        cp_commit();
        if (nk < NUM_K) {
            issue_half1(pA1, pB2, pB3, sA1 + naoff, sB2 + nboff, sB3 + nboff, nk * BK);
        }
        cp_commit();

        const unsigned aB = smA + (unsigned)buf * (A_STAGE * 2);
        const unsigned bB = smB + (unsigned)buf * (B_STAGE * 2);

        // k16 half 0: 8 ldmatrix, then a 32-mma burst that hides half 1's arrival.
        {
            const unsigned ap = aB + aLane + xa0;
            const unsigned bp = bB + bLane;
            unsigned af[4][4], bf[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i) ldm_x4(af[i], ap + (unsigned)i * A_ROW_B);
#pragma unroll
            for (int j = 0; j < 4; ++j) ldm_x4t(bf[j], bp + xb[j]);
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    mma16816(acc[i][2 * j], af[i], bf[j]);
                    mma16816(acc[i][2 * j + 1], af[i], bf[j] + 2);
                }
        }

        cp_wait<6>();   // k16 half 1 of stage k landed
        __syncthreads();  // half 1 visible to the whole block
        {
            const unsigned ap = aB + aLane + xa1;
            const unsigned bp = bB + bLane + (unsigned)B_HALF_B;
            unsigned af[4][4], bf[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i) ldm_x4(af[i], ap + (unsigned)i * A_ROW_B);
#pragma unroll
            for (int j = 0; j < 4; ++j) ldm_x4t(bf[j], bp + xb[j]);
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    mma16816(acc[i][2 * j], af[i], bf[j]);
                    mma16816(acc[i][2 * j + 1], af[i], bf[j] + 2);
                }
        }

        ++buf;
        if (buf == STAGES) buf = 0;
    }

    const int cRow = bm + wm * WM + lq;
    const int cCol = bn + wn * WN + 2 * lr;
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            float* p0 = C + (std::size_t)(cRow + i * 16) * N + cCol + j * 8;
            float* p1 = p0 + (std::size_t)8 * N;
            st_cs2(p0, acc[i][j][0], acc[i][j][1]);
            st_cs2(p1, acc[i][j][2], acc[i][j][3]);
        }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_opt;
    cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    gemm_kernel<<<NUM_M * NUM_N, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
