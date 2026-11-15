#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

// Round 2: hand-scheduled mma.sync pipeline (was: wmma + padded tiles + BK=16).
//  * BK = 64 (was 16) -> 256 block barriers over K instead of 1024.
//  * 3-stage cp.async pipeline, two whole 32 KB stages kept in flight
//    (cp.async.wait_group 1) so producers overlap the mma consumers.
//  * XOR-swizzled shared tiles (chunk ^= row & 7) replace the +8 padding:
//    conflict-free ldmatrix with zero wasted bytes, so 3 x 32 KB stages fit.
//  * 128x128 block tile, 8 warps of 32x64, 16 m16n8k16 accumulators per warp.
//  * GROUP_M = 16 rasterization keeps A/B panels resident in the 96 MB L2.
namespace gemm_opt {
constexpr int M = 16384, N = 16384, K = 16384;
constexpr int BM = 128, BN = 128, BK = 64;
constexpr int THREADS = 256;
constexpr int STAGES = 3;
constexpr int WM = 32, WN = 64;
constexpr int A_STAGE = BM * BK;
constexpr int B_STAGE = BK * BN;
constexpr int SMEM_BYTES = STAGES * (A_STAGE + B_STAGE) * (int)sizeof(__half);
constexpr int NUM_K = K / BK;
constexpr int NUM_M = M / BM, NUM_N = N / BN;
constexpr int GROUP_M = 16;
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "shape must tile exactly");
static_assert(NUM_M % GROUP_M == 0, "groups must divide the M tile count");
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

// Stage one BK slice of A (128x64) and B (64x128) into swizzled shared tiles.
__device__ __forceinline__ void load_stage(__half* As, __half* Bs, const __half* __restrict__ A,
                                           const __half* __restrict__ B, int bm, int bn, int k0,
                                           int tid) {
    using namespace gemm_opt;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int f = tid + it * THREADS;
        const int r = f >> 3, c = f & 7;
        cp_async16(As + r * BK + ((c ^ (r & 7)) << 3),
                   A + (std::size_t)(bm + r) * K + k0 + (c << 3));
    }
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int f = tid + it * THREADS;
        const int r = f >> 4, c = f & 15;
        cp_async16(Bs + r * BN + ((c ^ (r & 7)) << 3),
                   B + (std::size_t)(k0 + r) * N + bn + (c << 3));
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
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int lq = lane >> 2;
    const int lr = lane & 3;
    const int hh = lane >> 4;
    const int swz = lane & 7;
    const int rs = (lane >> 3) & 1;

    const int bpg = GROUP_M * NUM_N;
    const int pid = blockIdx.x;
    const int gid = pid / bpg;
    const int idx = pid - gid * bpg;
    const int bm = (gid * GROUP_M + (idx % GROUP_M)) * BM;
    const int bn = (idx / GROUP_M) * BN;

    // per-thread ldmatrix offsets in halfs; swizzle is row & 7 for both tiles
    const int aRow0 = (wm * WM + (lane & 7) + rs * 8) * BK;
    const int aRow1 = aRow0 + 16 * BK;
    int xa[4], rb[4], xb[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) xa[s] = ((s * 2 + hh) ^ swz) << 3;
#pragma unroll
    for (int s = 0; s < 4; ++s) rb[s] = (s * 16 + (lane & 7) + rs * 8) * BN;
#pragma unroll
    for (int j = 0; j < 4; ++j) xb[j] = (wn * 8 + ((2 * j + hh) ^ swz)) << 3;

    float acc[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int t = 0; t < 4; ++t) acc[i][j][t] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        load_stage(As + s * A_STAGE, Bs + s * B_STAGE, A, B, bm, bn, s * BK, tid);
        cp_commit();
    }

    int buf = 0;
    for (int k = 0; k < NUM_K; ++k) {
        cp_wait<STAGES - 2>();  // stage k landed, k+1 still in flight
        __syncthreads();

        const __half* As_k = As + buf * A_STAGE;
        const __half* Bs_k = Bs + buf * B_STAGE;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            unsigned af0[4], af1[4];
            ldm_x4(af0, As_k + aRow0 + xa[s]);
            ldm_x4(af1, As_k + aRow1 + xa[s]);
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                unsigned bf[4];
                ldm_x4t(bf, Bs_k + rb[s] + xb[jj]);
                mma16816(acc[0][2 * jj], af0, bf);
                mma16816(acc[0][2 * jj + 1], af0, bf + 2);
                mma16816(acc[1][2 * jj], af1, bf);
                mma16816(acc[1][2 * jj + 1], af1, bf + 2);
            }
        }

        int nb = buf + STAGES - 1;
        if (nb >= STAGES) nb -= STAGES;
        const int nk = k + STAGES - 1;
        if (nk < NUM_K)
            load_stage(As + nb * A_STAGE, Bs + nb * B_STAGE, A, B, bm, bn, nk * BK, tid);
        cp_commit();
        ++buf;
        if (buf == STAGES) buf = 0;
    }

    const int cRow = bm + wm * WM + lq;
    const int cCol = bn + wn * WN + 2 * lr;
#pragma unroll
    for (int i = 0; i < 2; ++i)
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
