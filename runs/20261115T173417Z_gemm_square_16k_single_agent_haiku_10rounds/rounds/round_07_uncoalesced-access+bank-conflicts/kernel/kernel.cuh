// FP16 x FP16 -> FP32 GEMM, M=N=K=16384. mma.sync m16n8k16.
// Block tile 128x256x64, 8 warps (2x4, each 64x64 outputs), 2-stage cp.async pipeline,
// XOR-swizzled smem (conflict-free ldmatrix), grouped block raster (16 M-tiles) for L2 reuse.
// Epilogue: each warp stages 16x64 fp32 slices through (reused) shared memory and writes
// full 256-B rows with 16-B stores instead of scattered 8-B stores.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gemm_opt {
constexpr int M = 16384, N = 16384, K = 16384;
constexpr int BM = 128, BN = 256, BK = 64, STAGES = 2, THREADS = 256;
constexpr int MT = M / BM, NT = N / BN, KT = K / BK;
constexpr int GROUP_M = 16;
constexpr int A_STAGE_BYTES = BM * BK * 2;  // 16 KB
constexpr int B_STAGE_BYTES = BK * BN * 2;  // 32 KB
constexpr int SMEM_BYTES = STAGES * (A_STAGE_BYTES + B_STAGE_BYTES);  // 96 KB
constexpr int CS_STRIDE = 68;               // floats per staged row (64 + 4 pad)
constexpr int EPI_BYTES = 8 * 16 * CS_STRIDE * 4;  // 34 KB, fits in pipeline smem
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "shape must tile");
static_assert(MT % GROUP_M == 0, "group must tile M");
static_assert(STAGES >= 2, "need at least 2 stages");
static_assert(EPI_BYTES <= SMEM_BYTES, "epilogue staging must fit");
}  // namespace gemm_opt

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int n>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(n));
}
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// C[M,N] = A[M,K] * B[K,N], row-major.
__global__ void __launch_bounds__(gemm_opt::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gemm_opt;
    extern __shared__ __align__(128) unsigned char smem[];
    // A stages: [STAGES][BM][BK]: row = 128 B, 16B chunks XOR (row&7)
    // B stages: [STAGES][BK][BN]: row = 512 B, 16B chunks XOR (row&7)
    const uint32_t sA_base = smem_u32(smem);
    const uint32_t sB_base = sA_base + STAGES * A_STAGE_BYTES;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;

    // grouped raster: GROUP_M consecutive M-tiles sweep all N-tiles
    const int b = blockIdx.x;
    const int g = b / (GROUP_M * NT);
    const int within = b - g * (GROUP_M * NT);
    const int m_tile = g * GROUP_M + within % GROUP_M;
    const int n_tile = within / GROUP_M;
    const int bm = m_tile * BM, bn = n_tile * BN;

    auto load_stage = [&](int s, int kt) {
        const int k0 = kt * BK;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int e = tid + i * THREADS;
            const int r = e >> 3, c = e & 7;
            const __half* src = A + (size_t)(bm + r) * K + k0 + c * 8;
            cp_async16(sA_base + s * A_STAGE_BYTES + r * 128 + ((c ^ (r & 7)) << 4), src);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = tid + i * THREADS;
            const int r = e >> 5, c = e & 31;
            const __half* src = B + (size_t)(k0 + r) * N + bn + c * 8;
            cp_async16(sB_base + s * B_STAGE_BYTES + r * 512 + ((c ^ (r & 7)) << 4), src);
        }
    };

    float acc[4][8][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int t = 0; t < 4; ++t) acc[i][j][t] = 0.f;

    load_stage(0, 0);
    cp_commit();

    for (int kt = 0; kt < KT; ++kt) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        {
            const int nk = kt + STAGES - 1;
            if (nk < KT) load_stage(nk % STAGES, nk);
            cp_commit();
        }
        const int s = kt % STAGES;
        const uint32_t a_base = sA_base + s * A_STAGE_BYTES;
        const uint32_t b_base = sB_base + s * B_STAGE_BYTES;

#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t af[4][4], bf[8][2];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = wm * 64 + i * 16 + (lane & 15);
                const int chunk = (kk >> 3) + (lane >> 4);
                const int phys = chunk ^ (row & 7);
                ldsm_x4(af[i][0], af[i][1], af[i][2], af[i][3], a_base + row * 128 + phys * 16);
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int krow = kk + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int chunk = wn * 8 + 2 * p + (lane >> 4);
                const int phys = chunk ^ (krow & 7);
                ldsm_x4_t(bf[2 * p][0], bf[2 * p][1], bf[2 * p + 1][0], bf[2 * p + 1][1],
                          b_base + krow * 512 + phys * 16);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) mma16816(acc[i][j], af[i], bf[j]);
        }
    }
    cp_wait<0>();
    __syncthreads();  // all warps done reading pipeline smem before it is reused for staging

    // Epilogue: per warp, stage 16 rows x 64 cols (fp32) at a time, then write 16B per lane.
    float* cs = reinterpret_cast<float*>(smem) + warp * 16 * CS_STRIDE;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r = lane >> 2, c = j * 8 + (lane & 3) * 2;
            *reinterpret_cast<float2*>(&cs[r * CS_STRIDE + c]) = make_float2(acc[i][j][0], acc[i][j][1]);
            *reinterpret_cast<float2*>(&cs[(r + 8) * CS_STRIDE + c]) = make_float2(acc[i][j][2], acc[i][j][3]);
        }
        __syncwarp();
        const size_t row0 = (size_t)(bm + wm * 64 + i * 16);
        const int col0 = bn + wn * 64;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = it * 32 + lane;
            const int r = idx >> 4, c4 = idx & 15;
            const float4 v = *reinterpret_cast<const float4*>(&cs[r * CS_STRIDE + c4 * 4]);
            *reinterpret_cast<float4*>(&C[(row0 + r) * N + col0 + c4 * 4]) = v;
        }
        __syncwarp();
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_opt;
    cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    const dim3 grid(MT * NT);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
