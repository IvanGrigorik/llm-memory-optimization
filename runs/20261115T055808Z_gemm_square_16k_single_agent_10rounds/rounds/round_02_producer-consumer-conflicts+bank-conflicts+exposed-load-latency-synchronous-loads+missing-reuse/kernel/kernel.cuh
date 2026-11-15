// Fixed-shape FP16 x FP16 -> FP32 tensor-core GEMM (M=N=K=16384, row-major).
// v2: 128x256x32 block tile (8 warps, 64x64 warp tile), 4-stage cp.async pipeline,
// 1 block/SM -> twice the work per barrier and two tiles in flight.
// XOR-swizzled shared memory, ldmatrix + mma.m16n8k16, grouped rasterization.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gk {
constexpr int M = 16384, N = 16384, K = 16384;
constexpr int BM = 128, BN = 256, BK = 32;
constexpr int STAGES = 4;
constexpr int THREADS = 256;
constexpr int MI = 4, NI = 8;                       // warp tile 64x64 -> 4x8 mma tiles
constexpr int A_SZ = BM * BK;                       // halves per stage
constexpr int B_SZ = BK * BN;
constexpr int SMEM_BYTES = STAGES * (A_SZ + B_SZ) * (int)sizeof(__half);  // 98304
constexpr int KTILES = K / BK;
constexpr int NUM_M = M / BM, NUM_N = N / BN;
constexpr int GROUP_N = 8;                          // rasterization group width (n-tiles)
constexpr int BPG = NUM_M * GROUP_N;                // blocks per group
constexpr int A_PER = (A_SZ / 8) / THREADS;         // 16B chunks per thread for A
constexpr int B_PER = (B_SZ / 8) / THREADS;         // 16B chunks per thread for B

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N_>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N_));
}
__device__ __forceinline__ void ldm_x4(uint32_t a, uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(a));
}
__device__ __forceinline__ void ldm_x4t(uint32_t a, uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
                 : "r"(a));
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
}  // namespace gk

__global__ void __launch_bounds__(gk::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gk;
    extern __shared__ __align__(16) char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);
    __half* Bs = As + STAGES * A_SZ;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warp_m = warp >> 2;   // 0..1 -> 64 rows each
    const int warp_n = warp & 3;    // 0..3 -> 64 cols each

    // Grouped rasterization: concurrent blocks form a compact tile region for L2 reuse.
    const int bid = blockIdx.x;
    const int gid = bid / BPG;
    const int idx = bid - gid * BPG;
    const int tile_n = gid * GROUP_N + (idx & (GROUP_N - 1));
    const int tile_m = idx / GROUP_N;
    const int bm = tile_m * BM;
    const int bn = tile_n * BN;

    // Per-lane swizzled shared offsets (XOR swizzle depends only on the lane).
    const int lane16 = lane >> 4;
    const int a_ml = (lane & 7) | (((lane >> 3) & 1) << 3);
    const int a_sw = (a_ml >> 1) & 3;
    const uint32_t a_base = (uint32_t)((warp_m * 64 + a_ml) * BK * 2);
    const uint32_t a_off0 = (uint32_t)((lane16 ^ a_sw) * 16);
    const uint32_t a_off1 = (uint32_t)(((2 + lane16) ^ a_sw) * 16);

    const int b_kl = (lane & 7) | (((lane >> 3) & 1) << 3);
    const int b_sw = lane & 7;
    const uint32_t b_base = (uint32_t)(b_kl * BN * 2);
    const uint32_t b_off[NI / 2] = {
        (uint32_t)(((warp_n * 8 + 0 + lane16) ^ b_sw) * 16),
        (uint32_t)(((warp_n * 8 + 2 + lane16) ^ b_sw) * 16),
        (uint32_t)(((warp_n * 8 + 4 + lane16) ^ b_sw) * 16),
        (uint32_t)(((warp_n * 8 + 6 + lane16) ^ b_sw) * 16)};

    const uint32_t sa_all = smem_addr(As);
    const uint32_t sb_all = smem_addr(Bs);
    const uint32_t stageA = (uint32_t)(A_SZ * 2);
    const uint32_t stageB = (uint32_t)(B_SZ * 2);

    auto load_stage = [&](int k0, int stage) {
        const uint32_t sa = sa_all + (uint32_t)stage * stageA;
        const uint32_t sb = sb_all + (uint32_t)stage * stageB;
#pragma unroll
        for (int i = 0; i < A_PER; ++i) {
            const int e = tid + i * THREADS;
            const int m = e >> 2, c = e & 3;
            const int p = c ^ ((m >> 1) & 3);
            cp_async16(sa + (uint32_t)((m * BK + p * 8) * 2),
                       A + (std::size_t)(bm + m) * K + k0 + c * 8);
        }
#pragma unroll
        for (int i = 0; i < B_PER; ++i) {
            const int e = tid + i * THREADS;
            const int kk = e >> 5, c = e & 31;
            const int p = c ^ (kk & 7);
            cp_async16(sb + (uint32_t)((kk * BN + p * 8) * 2),
                       B + (std::size_t)(k0 + kk) * N + bn + c * 8);
        }
    };

    float acc[MI][NI][4];
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            acc[i][j][0] = 0.f; acc[i][j][1] = 0.f; acc[i][j][2] = 0.f; acc[i][j][3] = 0.f;
        }

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        load_stage(s * BK, s);
        cp_commit();
    }

    int stage = 0;
    for (int kt = 0; kt < KTILES; ++kt) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        const uint32_t sa = sa_all + (uint32_t)stage * stageA;
        const uint32_t sb = sb_all + (uint32_t)stage * stageB;
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            uint32_t af[MI][4];
            uint32_t bf[NI][2];
#pragma unroll
            for (int i = 0; i < MI; ++i) {
                const uint32_t addr = sa + a_base + (uint32_t)(i * (16 * BK * 2)) + (kb ? a_off1 : a_off0);
                ldm_x4(addr, af[i][0], af[i][1], af[i][2], af[i][3]);
            }
#pragma unroll
            for (int j2 = 0; j2 < NI / 2; ++j2) {
                const uint32_t addr = sb + b_base + (uint32_t)(kb * (16 * BN * 2)) + b_off[j2];
                uint32_t d0, d1, d2, d3;
                ldm_x4t(addr, d0, d1, d2, d3);
                bf[j2 * 2][0] = d0; bf[j2 * 2][1] = d1;
                bf[j2 * 2 + 1][0] = d2; bf[j2 * 2 + 1][1] = d3;
            }
#pragma unroll
            for (int i = 0; i < MI; ++i)
#pragma unroll
                for (int j = 0; j < NI; ++j) mma16816(acc[i][j], af[i], bf[j]);
        }
        const int nxt = kt + STAGES - 1;
        if (nxt < KTILES) {
            int ns = stage + STAGES - 1;
            if (ns >= STAGES) ns -= STAGES;
            load_stage(nxt * BK, ns);
        }
        cp_commit();
        if (++stage == STAGES) stage = 0;
    }

    // Epilogue: direct float2 stores of the accumulators.
    const int row0 = bm + warp_m * 64;
    const int col0 = bn + warp_n * 64;
    const int r_lane = lane >> 2;
    const int c_lane = (lane & 3) * 2;
#pragma unroll
    for (int i = 0; i < MI; ++i) {
#pragma unroll
        for (int j = 0; j < NI; ++j) {
            const int r = row0 + i * 16 + r_lane;
            const int c = col0 + j * 8 + c_lane;
            *reinterpret_cast<float2*>(C + (std::size_t)r * N + c) =
                make_float2(acc[i][j][0], acc[i][j][1]);
            *reinterpret_cast<float2*>(C + (std::size_t)(r + 8) * N + c) =
                make_float2(acc[i][j][2], acc[i][j][3]);
        }
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gk;
    static bool configured = false;
    if (!configured) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        configured = true;
    }
    gemm_kernel<<<NUM_M * NUM_N, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
