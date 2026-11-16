// Specialized FP16xFP16 -> FP32 tensor-core GEMM, M=8192 N=28672 K=8192, row-major.
// 128x256 block tile, 256 threads (8 warps of 64x64), BK=32, 4-stage cp.async pipeline,
// XOR-swizzled conflict-free shared layout, GROUP_M=16 (L2-resident working set),
// evict-first .cs stores for C. With 4 stages the next stage is already resident, so the
// first k-step's fragments are prefetched BEFORE the barrier: the mma starts immediately
// after __syncthreads and the post-barrier ldmatrix bubble disappears.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gemm_opt {
constexpr int M = 8192, N = 28672, K = 8192;
constexpr int BM = 128, BN = 256, BK = 32;
constexpr int THREADS = 256;
constexpr int STAGES = 4;
constexpr int A_TILE = BM * BK;              // halves, 8192 B (swizzled, no pad)
constexpr int B_TILE = BK * BN;              // halves, 16384 B
constexpr int SMEM_BYTES = STAGES * (A_TILE + B_TILE) * 2;   // 98304 B
constexpr int WM = 64, WN = 64;              // warp tile (2x4 warp grid)
constexpr int MI = WM / 16;                  // 4 m-fragments
constexpr int NI = WN / 8;                   // 8 n-fragments
constexpr int GROUP_M = 16;                  // rasterization group (L2 reuse)
constexpr int K_ITERS = K / BK;              // 256
constexpr int NUM_PID_N = N / BN;            // 112
constexpr int NUM_PID_M = M / BM;            // 64
constexpr int NUM_IN_GROUP = GROUP_M * NUM_PID_N;
constexpr int NUM_BLOCKS = NUM_PID_M * NUM_PID_N;
}  // namespace gemm_opt

__device__ __forceinline__ uint32_t to_smem(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void ldm_x4(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldm_x4_t(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void st_cs_f2(void* p, float a, float b) {
    asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};" :: "l"(p), "f"(a), "f"(b) : "memory");
}

// One third of the (BM x BK) A tile plus (BK x BN) B tile copy (2 x 16B per thread).
// BK=32 -> 4 chunks per A row, swizzle mask (m>>1)&3 == i8>>1 keeps ldmatrix conflict free.
template <int PIECE>
__device__ __forceinline__ void load_piece(__half* As, __half* Bs,
                                           const __half* __restrict__ A, const __half* __restrict__ B,
                                           int bm, int bn, int k0, int tid) {
    using namespace gemm_opt;
    if (PIECE == 0) {
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int c = tid + t * THREADS;
            const int row = c >> 2;                 // 0..BM-1
            const int ch = c & 3;                   // 0..3
            cp_async16(to_smem(As + row * BK + ((ch ^ ((row >> 1) & 3)) << 3)),
                       A + (std::size_t)(bm + row) * K + k0 + (ch << 3));
        }
    } else {
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int c = tid + ((PIECE - 1) * 2 + t) * THREADS;
            const int row = c >> 5;                 // 0..BK-1
            const int ch = c & 31;                  // 0..31
            cp_async16(to_smem(Bs + row * BN + ((ch ^ (row & 7)) << 3)),
                       B + (std::size_t)(k0 + row) * N + bn + (ch << 3));
        }
    }
}

__global__ void __launch_bounds__(gemm_opt::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gemm_opt;
    extern __shared__ __align__(16) char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);
    __half* Bs = As + STAGES * A_TILE;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp >> 2;   // 0..1
    const int warp_n = warp & 3;    // 0..3
    const int g = lane >> 3;        // ldmatrix sub-matrix id
    const int ghi = g >> 1;
    const int i8 = lane & 7;
    const int amask = i8 >> 1;      // (m>>1)&3 for every m of this lane

    const int pid = blockIdx.x;
    const int group_id = pid / NUM_IN_GROUP;
    const int pid_in_group = pid - group_id * NUM_IN_GROUP;
    const int pid_m = group_id * GROUP_M + (pid_in_group % GROUP_M);
    const int pid_n = pid_in_group / GROUP_M;
    const int bm = pid_m * BM, bn = pid_n * BN;

    const int arow0 = (warp_m * WM + ((g & 1) << 3) + i8) * BK;
    const int bmask = (((g & 1) << 3) + i8) * BN;
    int boff[NI / 2];
    #pragma unroll
    for (int p = 0; p < NI / 2; ++p)
        boff[p] = bmask + (((warp_n * (WN / 8) + p * 2 + ghi) ^ i8) << 3);

    float acc[MI][NI][4];
    #pragma unroll
    for (int i = 0; i < MI; ++i)
        #pragma unroll
        for (int j = 0; j < NI; ++j) {
            acc[i][j][0] = 0.f; acc[i][j][1] = 0.f; acc[i][j][2] = 0.f; acc[i][j][3] = 0.f;
        }

    // Prologue: prime STAGES-1 stages.
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        load_piece<0>(As + s * A_TILE, Bs + s * B_TILE, A, B, bm, bn, s * BK, tid);
        load_piece<1>(As + s * A_TILE, Bs + s * B_TILE, A, B, bm, bn, s * BK, tid);
        load_piece<2>(As + s * A_TILE, Bs + s * B_TILE, A, B, bm, bn, s * BK, tid);
        asm volatile("cp.async.commit_group;");
    }
    asm volatile("cp.async.wait_group %0;" :: "n"(STAGES - 2));
    __syncthreads();

    uint32_t af0[MI][4], bf0[NI][2], af1[MI][4], bf1[NI][2];

    auto fetchA = [&](uint32_t (&af)[MI][4], const __half* As_s, int kk) {
        #pragma unroll
        for (int i = 0; i < MI; ++i)
            ldm_x4(af[i], to_smem(As_s + arow0 + i * 16 * BK + ((((kk * 2 + ghi)) ^ amask) << 3)));
    };
    auto fetchB = [&](uint32_t (&bf)[NI][2], const __half* Bs_s, int kk) {
        #pragma unroll
        for (int p = 0; p < NI / 2; ++p) {
            uint32_t r[4];
            ldm_x4_t(r, to_smem(Bs_s + boff[p] + kk * 16 * BN));
            bf[2 * p][0] = r[0]; bf[2 * p][1] = r[1];
            bf[2 * p + 1][0] = r[2]; bf[2 * p + 1][1] = r[3];
        }
    };
    auto compute = [&](const uint32_t (&af)[MI][4], const uint32_t (&bf)[NI][2]) {
        #pragma unroll
        for (int i = 0; i < MI; ++i)
            #pragma unroll
            for (int j = 0; j < NI; ++j)
                mma16816(acc[i][j], af[i], bf[j]);
    };

    // stage 0 fragments are fetched before entering the loop body.
    fetchA(af0, As, 0);
    fetchB(bf0, Bs, 0);

    int cur = 0, pf_stage = STAGES - 1, pf_k = (STAGES - 1) * BK;
    for (int kt = 0; kt < K_ITERS; ++kt) {
        const __half* As_s = As + cur * A_TILE;
        const __half* Bs_s = Bs + cur * B_TILE;
        __half* As_p = As + pf_stage * A_TILE;
        __half* Bs_p = Bs + pf_stage * B_TILE;
        const bool ld = (pf_k < K);

        fetchA(af1, As_s, 1);
        compute(af0, bf0);
        if (ld) load_piece<0>(As_p, Bs_p, A, B, bm, bn, pf_k, tid);
        fetchB(bf1, Bs_s, 1);
        compute(af1, bf1);
        if (ld) {
            load_piece<1>(As_p, Bs_p, A, B, bm, bn, pf_k, tid);
            load_piece<2>(As_p, Bs_p, A, B, bm, bn, pf_k, tid);
        }
        asm volatile("cp.async.commit_group;");

        // Next stage was loaded two iterations ago: prefetch its first k-step so the
        // mma after the barrier can start without waiting on shared memory.
        asm volatile("cp.async.wait_group %0;" :: "n"(STAGES - 2));
        if (kt + 1 < K_ITERS) {
            const int ns = (cur + 1) & (STAGES - 1);
            fetchA(af0, As + ns * A_TILE, 0);
            fetchB(bf0, Bs + ns * B_TILE, 0);
        }
        __syncthreads();

        pf_k += BK;
        cur = (cur + 1) & (STAGES - 1);
        pf_stage = (pf_stage + 1) & (STAGES - 1);
    }

    const int cg = lane >> 2;
    const int tig = lane & 3;
    #pragma unroll
    for (int i = 0; i < MI; ++i) {
        #pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int r0 = bm + warp_m * WM + i * 16 + cg;
            const int c0 = bn + warp_n * WN + j * 8 + tig * 2;
            st_cs_f2(&C[(std::size_t)r0 * N + c0], acc[i][j][0], acc[i][j][1]);
            st_cs_f2(&C[(std::size_t)(r0 + 8) * N + c0], acc[i][j][2], acc[i][j][3]);
        }
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_opt;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        configured = true;
    }
    gemm_kernel<<<NUM_BLOCKS, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
