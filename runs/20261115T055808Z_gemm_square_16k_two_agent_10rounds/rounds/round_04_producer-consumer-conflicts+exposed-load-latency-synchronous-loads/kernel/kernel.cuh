#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

// Round 4 -- "Producer-consumer conflicts" + "Exposed load latency" on top of round 3.
//  * 16 warps (512 threads) instead of 8 on the same 128x256x32 / 4-stage pipeline:
//    warp grid 2 x 8 with 64x32 warp tiles, so each SM sub-partition owns 4 warps and
//    the ldmatrix / barrier stalls of one warp are covered by the other three.
//  * 64x32 warp tiles need only 64 accumulators, so 512 threads still fit the register
//    file; every A (4 x ldmatrix.x4) and B (2 x ldmatrix.x4.trans) fragment of a k16
//    step is loaded up front, giving one 16-mma dependency-free burst per step.
//  * Cheaper producer: each thread's global + shared addresses are hoisted out of the
//    k loop, so a stage is 3 cp.async plus a few adds, and the next stage is still
//    issued right after the barrier (wait_group 2 -> 2 stages stay in flight).
//  * Block tile, 4-stage pipeline, supertile rasterization and the XOR swizzles are
//    unchanged from round 3.
namespace gemm_opt {
constexpr int M = 16384, N = 16384, K = 16384;
constexpr int BM = 128, BN = 256, BK = 32;
constexpr int THREADS = 512;      // 16 warps
constexpr int STAGES = 4;         // 4 x 24 KB = 96 KB
constexpr int WM = 64, WN = 32;   // per-warp C tile, warps laid out 2 x 8
constexpr int A_STAGE = BM * BK;  // 4096 halfs = 8 KB
constexpr int B_STAGE = BK * BN;  // 8192 halfs = 16 KB
constexpr int SMEM_BYTES = STAGES * (A_STAGE + B_STAGE) * (int)sizeof(__half);
constexpr int NUM_K = K / BK;
constexpr int NUM_M = M / BM, NUM_N = N / BN;
constexpr int SUP_M = 16, SUP_N = 8;              // C tiles per L2 supertile
constexpr int SUPER = SUP_M * SUP_N;              // 128 blocks ~ one wave
constexpr int NUM_SUP_N = NUM_N / SUP_N;
constexpr int A_ROW_B = 16 * BK * 2;   // bytes between the m16 tiles of A
constexpr int B_HALF_B = 16 * BN * 2;  // bytes between the two k16 halves of a B stage
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "shape must tile exactly");
static_assert(NUM_M % SUP_M == 0 && NUM_N % SUP_N == 0, "supertiles must divide the grid");
static_assert(SMEM_BYTES <= 101376, "must fit the opt-in shared limit");
static_assert(2 * WM == BM && 8 * WN == BN, "warp grid must cover the block tile");
static_assert(THREADS == 16 * 32, "16 warps");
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

// Stage one BK=32 slice of A (128x32) and B (32x256) into the swizzled shared tiles.
// Source pointer and shared address are per-thread constants -> 3 cp.async per stage.
__device__ __forceinline__ void load_stage(unsigned sA, unsigned sB, const __half* __restrict__ pA,
                                           const __half* __restrict__ pB, int stage, int k0) {
    using namespace gemm_opt;
    cp_async16(sA + (unsigned)stage * (A_STAGE * 2), pA + k0);
    const __half* q = pB + (std::size_t)k0 * N;
    const unsigned ob = (unsigned)stage * (B_STAGE * 2);
    cp_async16(sB + ob, q);
    cp_async16(sB + ob + B_HALF_B, q + 16 * N);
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
    const int wm = warp >> 3;   // 0..1 -> A rows (64 each)
    const int wn = warp & 7;    // 0..7 -> B cols (32 each)
    const int lq = lane >> 2;
    const int lr = lane & 3;
    const int hh = lane >> 4;
    const int rs = (lane >> 3) & 1;
    const int swzA = (lane >> 1) & 3;   // == (A row >> 1) & 3 for this lane
    const int swzB = lane & 7;          // == (B row) & 7 for this lane

    // 2-D supertile rasterization (as round 3): a 16x8-tile supertile ~ one wave, so its
    // A panel stays hot in L2 while its B columns stream through.
    const int pid = blockIdx.x;
    const int sid = pid / SUPER;
    const int off = pid - sid * SUPER;
    const int gm = sid / NUM_SUP_N;
    const int gn = sid - gm * NUM_SUP_N;
    const int bm = (gm * SUP_M + (off % SUP_M)) * BM;
    const int bn = (gn * SUP_N + (off / SUP_M)) * BN;
    const __half* Abase = A + (std::size_t)bm * K;
    const __half* Bbase = B + bn;

    // Producer addresses, hoisted out of the k loop.
    // A: 128 rows x 4 chunks = 512 chunks, one per thread (64 B rows -> full sectors).
    const int aR = tid >> 2, aC = tid & 3;
    const __half* pA = Abase + (std::size_t)aR * K + (aC << 3);
    const unsigned sA = smA + (unsigned)((aR * BK + ((aC ^ ((aR >> 1) & 3)) << 3)) * 2);
    // B: 32 rows x 32 chunks = 1024 chunks, two per thread (rows bR and bR + 16).
    const int bR = tid >> 5, bC = tid & 31;
    const __half* pB = Bbase + (std::size_t)bR * N + (bC << 3);
    const unsigned sB = smB + (unsigned)((bR * BN + ((bC ^ (bR & 7)) << 3)) * 2);

    // Consumer (ldmatrix) byte offsets for this lane.
    const unsigned aLane = (unsigned)((wm * WM + (lane & 7) + rs * 8) * BK * 2);
    const unsigned bLane = (unsigned)(((lane & 7) + rs * 8) * BN * 2);
    unsigned xa[2], xb[2];
#pragma unroll
    for (int s = 0; s < 2; ++s) xa[s] = (unsigned)(((s * 2 + hh) ^ swzA) << 4);
#pragma unroll
    for (int j = 0; j < 2; ++j) xb[j] = (unsigned)(((wn * 4 + 2 * j + hh) ^ swzB) << 4);

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int t = 0; t < 4; ++t) acc[i][j][t] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        load_stage(sA, sB, pA, pB, s, s * BK);
        cp_commit();
    }

    int buf = 0;
    for (int k = 0; k < NUM_K; ++k) {
        cp_wait<STAGES - 2>();  // stage k has landed; k+1 and k+2 are still in flight
        __syncthreads();        // stage k visible; every warp finished reading stage k-1

        // Issue stage k+STAGES-1 first: its buffer (k-1) was freed by the barrier, so the
        // copies overlap the whole mma loop of this step.
        int nb = buf + STAGES - 1;
        if (nb >= STAGES) nb -= STAGES;
        const int nk = k + STAGES - 1;
        if (nk < NUM_K) load_stage(sA, sB, pA, pB, nb, nk * BK);
        cp_commit();

        const unsigned aB = smA + (unsigned)buf * (A_STAGE * 2);
        const unsigned bB = smB + (unsigned)buf * (B_STAGE * 2);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const unsigned ap = aB + aLane + xa[s];
            const unsigned bp = bB + bLane + (unsigned)s * B_HALF_B;
            unsigned af[4][4], bf[2][4];
#pragma unroll
            for (int i = 0; i < 4; ++i) ldm_x4(af[i], ap + (unsigned)i * A_ROW_B);
#pragma unroll
            for (int j = 0; j < 2; ++j) ldm_x4t(bf[j], bp + xb[j]);
#pragma unroll
            for (int j = 0; j < 2; ++j)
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
        for (int j = 0; j < 4; ++j) {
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
