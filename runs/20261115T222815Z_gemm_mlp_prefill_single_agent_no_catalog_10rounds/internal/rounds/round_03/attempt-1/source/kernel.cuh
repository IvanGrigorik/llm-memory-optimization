// Specialized FP16xFP16 -> FP32 tensor-core GEMM, M=8192 N=28672 K=8192, row-major.
// 128x128 block tile, 256 threads (8 warps of 64x32), BK=64, 3-stage cp.async pipeline,
// XOR-swizzled shared layout (no padding, conflict free), software-pipelined fragments.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gemm_opt {
constexpr int M = 8192, N = 28672, K = 8192;
constexpr int BM = 128, BN = 128, BK = 64;
constexpr int THREADS = 256;
constexpr int STAGES = 3;
constexpr int A_TILE = BM * BK;              // halves, 16384 B (swizzled, no pad)
constexpr int B_TILE = BK * BN;              // halves, 16384 B
constexpr int SMEM_BYTES = STAGES * (A_TILE + B_TILE) * 2;   // 98304 B
constexpr int WM = 64, WN = 32;              // warp tile (2x4 warp grid)
constexpr int MI = WM / 16;                  // 4 m-fragments
constexpr int NI = WN / 8;                   // 4 n-fragments
constexpr int KSTEP = BK / 16;               // 4 mma k-steps per stage
constexpr int GROUP_M = 16;                  // rasterization group (L2 reuse)
constexpr int K_ITERS = K / BK;              // 128
constexpr int NUM_PID_N = N / BN;            // 224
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

// One (BM x BK) A tile + one (BK x BN) B tile. 16B chunks, XOR swizzle on the chunk index.
__device__ __forceinline__ void load_tiles(__half* As, __half* Bs,
                                           const __half* __restrict__ A, const __half* __restrict__ B,
                                           int bm, int bn, int k0, int tid) {
    using namespace gemm_opt;
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int c = tid + t * THREADS;
        const int row = c >> 3;                 // 0..BM-1
        const int ch = c & 7;                   // 0..7
        cp_async16(to_smem(As + row * BK + ((ch ^ (row & 7)) << 3)),
                   A + (std::size_t)(bm + row) * K + k0 + (ch << 3));
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int c = tid + t * THREADS;
        const int row = c >> 4;                 // 0..BK-1
        const int ch = c & 15;                  // 0..15
        cp_async16(to_smem(Bs + row * BN + ((ch ^ (row & 7)) << 3)),
                   B + (std::size_t)(k0 + row) * N + bn + (ch << 3));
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

    const int pid = blockIdx.x;
    const int group_id = pid / NUM_IN_GROUP;
    const int pid_in_group = pid - group_id * NUM_IN_GROUP;
    const int pid_m = group_id * GROUP_M + (pid_in_group % GROUP_M);
    const int pid_n = pid_in_group / GROUP_M;
    const int bm = pid_m * BM, bn = pid_n * BN;

    // Swizzled shared offsets (row parts constant over K).
    int arow[MI], amask[MI];
    #pragma unroll
    for (int i = 0; i < MI; ++i) {
        const int m = warp_m * WM + i * 16 + ((g & 1) << 3) + i8;
        arow[i] = m * BK;
        amask[i] = m & 7;
    }
    const int bmask = ((g & 1) << 3) + i8;      // k row inside the stage (0..15)
    int boff[NI / 2];
    #pragma unroll
    for (int p = 0; p < NI / 2; ++p)
        boff[p] = bmask * BN + ((((warp_n * (WN / 8) + p * 2 + ghi)) ^ (bmask & 7)) << 3);

    float acc[MI][NI][4];
    #pragma unroll
    for (int i = 0; i < MI; ++i)
        #pragma unroll
        for (int j = 0; j < NI; ++j) {
            acc[i][j][0] = 0.f; acc[i][j][1] = 0.f; acc[i][j][2] = 0.f; acc[i][j][3] = 0.f;
        }

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        load_tiles(As + s * A_TILE, Bs + s * B_TILE, A, B, bm, bn, s * BK, tid);
        asm volatile("cp.async.commit_group;");
    }

    uint32_t af[2][MI][4], bf[2][NI][2];
    int stage = 0, pf_stage = STAGES - 1, pf_k = (STAGES - 1) * BK;
    int cur = 0;

    // Load fragments for k-step `kk` of stage `st`.
    auto fetch = [&](int buf, const __half* As_s, const __half* Bs_s, int kk) {
        #pragma unroll
        for (int i = 0; i < MI; ++i)
            ldm_x4(af[buf][i], to_smem(As_s + arow[i] + ((((kk * 2 + ghi)) ^ amask[i]) << 3)));
        #pragma unroll
        for (int p = 0; p < NI / 2; ++p) {
            uint32_t r[4];
            ldm_x4_t(r, to_smem(Bs_s + boff[p] + kk * 16 * BN));
            bf[buf][2 * p][0] = r[0]; bf[buf][2 * p][1] = r[1];
            bf[buf][2 * p + 1][0] = r[2]; bf[buf][2 * p + 1][1] = r[3];
        }
    };

    fetch(0, As, Bs, 0);
    for (int kt = 0; kt < K_ITERS; ++kt) {
        asm volatile("cp.async.wait_group %0;" :: "n"(STAGES - 2));
        __syncthreads();

        const __half* As_s = As + stage * A_TILE;
        const __half* Bs_s = Bs + stage * B_TILE;
        #pragma unroll
        for (int kk = 0; kk < KSTEP; ++kk) {
            const int nxt = cur ^ 1;
            if (kk + 1 < KSTEP) fetch(nxt, As_s, Bs_s, kk + 1);   // overlaps with the mma below
            #pragma unroll
            for (int i = 0; i < MI; ++i)
                #pragma unroll
                for (int j = 0; j < NI; ++j)
                    mma16816(acc[i][j], af[cur][i], bf[cur][j]);
            cur = nxt;
        }

        if (pf_k < K) load_tiles(As + pf_stage * A_TILE, Bs + pf_stage * B_TILE, A, B, bm, bn, pf_k, tid);
        asm volatile("cp.async.commit_group;");

        pf_k += BK;
        stage = (stage + 1 == STAGES) ? 0 : stage + 1;
        pf_stage = (pf_stage + 1 == STAGES) ? 0 : pf_stage + 1;
        // Fragments for the next stage's first k-step cannot be prefetched before
        // the barrier, so fetch them right after the pipeline advance.
        fetch(cur, As + stage * A_TILE, Bs + stage * B_TILE, 0);
    }

    const int cg = lane >> 2;
    const int tig = lane & 3;
    #pragma unroll
    for (int i = 0; i < MI; ++i) {
        #pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int r0 = bm + warp_m * WM + i * 16 + cg;
            const int c0 = bn + warp_n * WN + j * 8 + tig * 2;
            *reinterpret_cast<float2*>(&C[(std::size_t)r0 * N + c0]) =
                make_float2(acc[i][j][0], acc[i][j][1]);
            *reinterpret_cast<float2*>(&C[(std::size_t)(r0 + 8) * N + c0]) =
                make_float2(acc[i][j][2], acc[i][j][3]);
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
