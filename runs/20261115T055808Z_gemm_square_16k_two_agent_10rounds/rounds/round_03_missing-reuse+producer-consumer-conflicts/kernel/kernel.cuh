#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

// Round 3: 128x256 block tile, 4-stage BK=32 cp.async pipeline, 64x64 warp tiles.
//  * Missing reuse: the larger tile cuts DRAM traffic per FLOP by 1.33x, and a
//    16x8-tile supertile rasterization (~one 128-block wave of 142 SMs) keeps a
//    supertile's A panel resident in the 96 MB L2 while its B columns stream past.
//  * Producer-consumer: the next stage's cp.async is issued right after the barrier
//    and before the mma loop, so two 24 KB stages stay in flight (wait_group 2);
//    64x64 warp tiles cut ldmatrix per mma from 6/16 to 8/32.
//  * Shared tiles stay XOR-swizzled (A: chunk ^= (row>>1)&3 for the 64 B rows of
//    BK=32, B: chunk ^= row&7), so ldmatrix is bank-conflict free with no padding.
namespace gemm_opt {
constexpr int M = 16384, N = 16384, K = 16384;
constexpr int BM = 128, BN = 256, BK = 32;
constexpr int THREADS = 256;   // 8 warps
constexpr int STAGES = 4;      // 4 x 24 KB = 96 KB
constexpr int WM = 64, WN = 64;  // per-warp C tile, warps laid out 2 x 4
constexpr int A_STAGE = BM * BK;   // 4096 halfs = 8 KB
constexpr int B_STAGE = BK * BN;   // 8192 halfs = 16 KB
constexpr int SMEM_BYTES = STAGES * (A_STAGE + B_STAGE) * (int)sizeof(__half);
constexpr int NUM_K = K / BK;
constexpr int NUM_M = M / BM, NUM_N = N / BN;
constexpr int SUP_M = 16, SUP_N = 8;              // C tiles per L2 supertile
constexpr int SUPER = SUP_M * SUP_N;              // 128 blocks ~ one wave
constexpr int NUM_SUP_N = NUM_N / SUP_N;
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "shape must tile exactly");
static_assert(NUM_M % SUP_M == 0 && NUM_N % SUP_N == 0, "supertiles must divide the grid");
static_assert(SMEM_BYTES <= 101376, "must fit the opt-in shared limit");
}  // namespace gemm_opt

__device__ __forceinline__ void cp_async16(__half* dst, const __half* src) {
    unsigned s = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int NG>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(NG)); }

__device__ __forceinline__ void ldm_x4(unsigned* r, const __half* p) {
    unsigned s = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(s));
}
__device__ __forceinline__ void ldm_x4t(unsigned* r, const __half* p) {
    unsigned s = (unsigned)__cvta_generic_to_shared(p);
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

// Stage one BK=32 slice of A (128x32) and B (32x256) into swizzled shared tiles.
// Abase = A + bm*K, Bbase = B + bn; both rows start 16 B aligned.
__device__ __forceinline__ void load_stage(__half* As, __half* Bs, const __half* __restrict__ Abase,
                                           const __half* __restrict__ Bbase, int k0, int tid) {
    using namespace gemm_opt;
    // A: 128 rows x 4 16-B chunks = 512 chunks, 2 per thread (64 B per row -> full sectors)
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int f = tid + it * THREADS;
        const int r = f >> 2, c = f & 3;
        cp_async16(As + r * BK + ((c ^ ((r >> 1) & 3)) << 3),
                   Abase + (std::size_t)r * K + k0 + (c << 3));
    }
    // B: 32 rows x 32 16-B chunks = 1024 chunks, 4 per thread (512 B per row -> perfect)
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int f = tid + it * THREADS;
        const int r = f >> 5, c = f & 31;
        cp_async16(Bs + r * BN + ((c ^ (r & 7)) << 3),
                   Bbase + (std::size_t)(k0 + r) * N + (c << 3));
    }
}

__global__ void __launch_bounds__(gemm_opt::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gemm_opt;
    extern __shared__ __align__(16) char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);
    __half* Bs = As + STAGES * A_STAGE;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp >> 2;   // 0..1 -> A rows
    const int wn = warp & 3;    // 0..3 -> B cols
    const int lq = lane >> 2;
    const int lr = lane & 3;
    const int hh = lane >> 4;
    const int rs = (lane >> 3) & 1;
    const int swzA = (lane >> 1) & 3;   // (row>>1)&3 for the lane's A row
    const int swzB = lane & 7;

    // 2-D supertile rasterization: one supertile (16 x 8 C tiles = 128 blocks) is about
    // one wave, so its A panel stays hot in L2 while its B columns stream through.
    const int pid = blockIdx.x;
    const int sid = pid / SUPER;
    const int off = pid - sid * SUPER;
    const int gm = sid / NUM_SUP_N;
    const int gn = sid - gm * NUM_SUP_N;
    const int bm = (gm * SUP_M + (off % SUP_M)) * BM;
    const int bn = (gn * SUP_N + (off / SUP_M)) * BN;

    const __half* Abase = A + (std::size_t)bm * K;
    const __half* Bbase = B + bn;

    // per-lane ldmatrix offsets in halfs
    const int aRow = (wm * WM + (lane & 7) + rs * 8) * BK;   // + i*16*BK per m16 tile
    const int aRowStep = 16 * BK;
    int xa[2], rb[2], xb[4];
#pragma unroll
    for (int s = 0; s < 2; ++s) xa[s] = ((s * 2 + hh) ^ swzA) << 3;
#pragma unroll
    for (int s = 0; s < 2; ++s) rb[s] = (s * 16 + (lane & 7) + rs * 8) * BN;
#pragma unroll
    for (int j = 0; j < 4; ++j) xb[j] = (wn * 8 + ((2 * j + hh) ^ swzB)) << 3;

    float acc[4][8][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int t = 0; t < 4; ++t) acc[i][j][t] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        load_stage(As + s * A_STAGE, Bs + s * B_STAGE, Abase, Bbase, s * BK, tid);
        cp_commit();
    }

    int buf = 0;
    for (int k = 0; k < NUM_K; ++k) {
        cp_wait<STAGES - 2>();  // stage k has landed, k+1 and k+2 are still in flight
        __syncthreads();        // stage k visible; every warp is done reading stage k-1

        // Issue stage k+STAGES-1 first: its buffer (k-1) is free after the barrier, so
        // the copy overlaps the whole mma loop instead of trailing it.
        int nb = buf + STAGES - 1;
        if (nb >= STAGES) nb -= STAGES;
        const int nk = k + STAGES - 1;
        if (nk < NUM_K)
            load_stage(As + nb * A_STAGE, Bs + nb * B_STAGE, Abase, Bbase, nk * BK, tid);
        cp_commit();

        const __half* As_k = As + buf * A_STAGE;
        const __half* Bs_k = Bs + buf * B_STAGE;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            unsigned af[4][4];
#pragma unroll
            for (int i = 0; i < 4; ++i) ldm_x4(af[i], As_k + aRow + i * aRowStep + xa[s]);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned bf[4];
                ldm_x4t(bf, Bs_k + rb[s] + xb[j]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    mma16816(acc[i][2 * j], af[i], bf);
                    mma16816(acc[i][2 * j + 1], af[i], bf + 2);
                }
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
            *reinterpret_cast<float2*>(p0) = make_float2(acc[i][j][0], acc[i][j][1]);
            *reinterpret_cast<float2*>(p1) = make_float2(acc[i][j][2], acc[i][j][3]);
        }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_opt;
    cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    gemm_kernel<<<NUM_M * NUM_N, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
