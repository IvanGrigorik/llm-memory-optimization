// Specialized FP16xFP16 -> FP32 tensor-core GEMM, M=8192 N=28672 K=8192, row-major.
// 128x128 block tile (8 warps, 64x32 warp tile), BK=32, 3-stage cp.async pipeline,
// ldmatrix + mma.m16n8k16, padded shared layout (conflict free), grouped rasterization.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gemm_opt {
constexpr int M = 8192, N = 28672, K = 8192;
constexpr int BM = 128, BN = 128, BK = 32;
constexpr int THREADS = 256;
constexpr int STAGES = 3;
constexpr int PAD = 8;
constexpr int A_LD = BK + PAD;          // 40 halves = 80 B  (16B aligned rows, conflict free)
constexpr int B_LD = BN + PAD;          // 136 halves = 272 B (conflict free)
constexpr int A_TILE = BM * A_LD;       // halves
constexpr int B_TILE = BK * B_LD;       // halves
constexpr int SMEM_BYTES = STAGES * (A_TILE + B_TILE) * 2;
constexpr int WM = 64, WN = 32;         // warp tile
constexpr int MI = WM / 16;             // 4 m-fragments
constexpr int NI = WN / 8;              // 4 n-fragments
constexpr int GROUP_M = 16;             // rasterization group (L2 reuse)
constexpr int K_ITERS = K / BK;
constexpr int NUM_PID_N = N / BN;
constexpr int NUM_IN_GROUP = GROUP_M * NUM_PID_N;
constexpr int NUM_BLOCKS = (M / BM) * (N / BN);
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

// 16B-per-thread cooperative copy of one (BM x BK) A tile and one (BK x BN) B tile.
__device__ __forceinline__ void load_tiles(__half* As, __half* Bs,
                                           const __half* __restrict__ A, const __half* __restrict__ B,
                                           int bm, int bn, int k0, int tid) {
    using namespace gemm_opt;
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int c = tid + t * THREADS;
        const int row = c >> 2;                 // 0..BM-1
        const int col = (c & 3) << 3;           // 0,8,16,24
        cp_async16(to_smem(As + row * A_LD + col),
                   A + (std::size_t)(bm + row) * K + k0 + col);
    }
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int c = tid + t * THREADS;
        const int row = c >> 4;                 // 0..BK-1
        const int col = (c & 15) << 3;          // 0..120
        cp_async16(to_smem(Bs + row * B_LD + col),
                   B + (std::size_t)(k0 + row) * N + bn + col);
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
    const int i8 = lane & 7;        // row inside sub-matrix

    // Grouped rasterization: consecutive blocks fill a GROUP_M-tall M slab first,
    // so an A panel stays resident in L2 and B is streamed once per slab.
    const int pid = blockIdx.x;
    const int group_id = pid / NUM_IN_GROUP;
    const int pid_in_group = pid - group_id * NUM_IN_GROUP;
    const int pid_m = group_id * GROUP_M + (pid_in_group % GROUP_M);
    const int pid_n = pid_in_group / GROUP_M;
    const int bm = pid_m * BM, bn = pid_n * BN;

    // Per-lane shared-memory offsets for the fragment loads (constant over K).
    int a_off[MI], b_off[2];
    #pragma unroll
    for (int i = 0; i < MI; ++i)
        a_off[i] = (warp_m * WM + i * 16 + ((g & 1) << 3) + i8) * A_LD + ((g >> 1) << 3);
    #pragma unroll
    for (int p = 0; p < 2; ++p)
        b_off[p] = (((g & 1) << 3) + i8) * B_LD + warp_n * WN + p * 16 + ((g >> 1) << 3);

    float acc[MI][NI][4];
    #pragma unroll
    for (int i = 0; i < MI; ++i)
        #pragma unroll
        for (int j = 0; j < NI; ++j) {
            acc[i][j][0] = 0.f; acc[i][j][1] = 0.f; acc[i][j][2] = 0.f; acc[i][j][3] = 0.f;
        }

    // Prologue: fill STAGES-1 stages.
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        load_tiles(As + s * A_TILE, Bs + s * B_TILE, A, B, bm, bn, s * BK, tid);
        asm volatile("cp.async.commit_group;");
    }

    int stage = 0, pf_stage = STAGES - 1, pf_k = (STAGES - 1) * BK;
    for (int kt = 0; kt < K_ITERS; ++kt) {
        asm volatile("cp.async.wait_group %0;" :: "n"(STAGES - 2));
        __syncthreads();

        const __half* As_s = As + stage * A_TILE;
        const __half* Bs_s = Bs + stage * B_TILE;
        #pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {
            uint32_t af[MI][4], bf[NI][2];
            #pragma unroll
            for (int i = 0; i < MI; ++i) ldm_x4(af[i], to_smem(As_s + a_off[i] + kk * 16));
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                uint32_t r[4];
                ldm_x4_t(r, to_smem(Bs_s + b_off[p] + kk * 16 * B_LD));
                bf[2 * p][0] = r[0]; bf[2 * p][1] = r[1];
                bf[2 * p + 1][0] = r[2]; bf[2 * p + 1][1] = r[3];
            }
            #pragma unroll
            for (int i = 0; i < MI; ++i)
                #pragma unroll
                for (int j = 0; j < NI; ++j)
                    mma16816(acc[i][j], af[i], bf[j]);
        }

        if (pf_k < K) load_tiles(As + pf_stage * A_TILE, Bs + pf_stage * B_TILE, A, B, bm, bn, pf_k, tid);
        asm volatile("cp.async.commit_group;");

        pf_k += BK;
        stage = (stage + 1 == STAGES) ? 0 : stage + 1;
        pf_stage = (pf_stage + 1 == STAGES) ? 0 : pf_stage + 1;
    }

    // Epilogue: m16n8 accumulator -> two float2 stores per fragment (32B per 4 lanes).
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
