// Multistage cp.async + ldmatrix tensor-core GEMM for one fixed FP16 shape. Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gemm_v1 {
constexpr int M = 8192, N = 28672, K = 8192;   // the only shape
constexpr int BM = 256, BN = 128, BK = 64;     // wider k tile -> fewer block barriers
constexpr int STAGES = 2;
constexpr int THREADS = 256;                   // 8 warps in a 4x2 layout
constexpr int GROUP_M = 8;                     // rasterization group along M
constexpr int NUM_K = K / BK;
constexpr int A_STAGE = BM * BK;               // halfs per A stage
constexpr int B_STAGE = BK * BN;               // halfs per B stage
constexpr int SMEM_BYTES = STAGES * (A_STAGE + B_STAGE) * 2;

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int NN>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(NN) : "memory"); }

__device__ __forceinline__ void ldm_x4(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldm_x4_t(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
}  // namespace gemm_v1

// C[M,N] = A[M,K] * B[K,N], row-major. Block tile 256x128x64, 2-stage cp.async pipeline,
// XOR-swizzled shared tiles read with ldmatrix (conflict-free), warp tile 64x64 via m16n8k16 mma.
// The B-pair ldmatrix loads are interleaved with the first half of the mma so the tensor pipe
// starts while the remaining shared loads are still in flight.
__global__ void __launch_bounds__(gemm_v1::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gemm_v1;
    extern __shared__ __align__(16) __half smem[];
    __half* sA = smem;
    __half* sB = smem + STAGES * A_STAGE;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1;

    // grouped rasterization: GROUP_M M-blocks per group, walk N inside the group (L2 reuse)
    const int num_n = N / BN;
    const int gsz = GROUP_M * num_n;
    const int gid = blockIdx.x / gsz;
    const int rem = blockIdx.x - gid * gsz;
    const int bm = (gid * GROUP_M + (rem % GROUP_M)) * BM;
    const int bn = (rem / GROUP_M) * BN;

    // copy coordinates (tile-local): 8 x 16 B for A (one 128 B row chunk per 8 lanes),
    // 4 x 16 B for B. Successive rows are 256 units apart in both tiles.
    const int aU = tid & 7;
    const int aR0 = tid >> 3;
    const int aSbase = aR0 * 8 + (aU ^ (aR0 & 7));
    const __half* aGbase = A + (std::size_t)(bm + aR0) * K + aU * 8;

    const int bU = tid & 15;
    const int bK0 = tid >> 4;
    const int bSbase = bK0 * 16 + (bU ^ (bK0 & 7));
    const __half* bGbase = B + (std::size_t)bK0 * N + bn + bU * 8;

    auto load = [&](int kt, int stage) {
        __half* pa = sA + stage * A_STAGE;
        __half* pb = sB + stage * B_STAGE;
        const __half* ag = aGbase + (std::size_t)kt * BK;
        const __half* bg = bGbase + (std::size_t)kt * BK * N;
        #pragma unroll
        for (int i = 0; i < 8; ++i) cp_async16(pa + (aSbase + i * 256) * 8, ag + (std::size_t)i * 32 * K);
        #pragma unroll
        for (int i = 0; i < 4; ++i) cp_async16(pb + (bSbase + i * 256) * 8, bg + (std::size_t)i * 16 * N);
    };

    float acc[4][8][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      #pragma unroll
      for (int j = 0; j < 8; ++j)
        #pragma unroll
        for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    load(0, 0); cp_commit();

    // ldmatrix lane offsets (loop invariant): A regs come out as {m, m+8} x {k-lo, k-hi}.
    const int aRowIn = lane & 15;
    const int aUoff = (lane >> 4) & 1;
    const int bRowIn = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int bUoff = (lane >> 4) & 1;

    int st = 0;
    for (int kt = 0; kt < NUM_K; ++kt) {
        cp_wait<0>();
        __syncthreads();
        if (kt + 1 < NUM_K) load(kt + 1, st ^ 1);
        cp_commit();

        const __half* pa = sA + st * A_STAGE;
        const __half* pb = sB + st * B_STAGE;

        #pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks) {
            uint32_t af[4][4];
            uint32_t bf[4][4];
            const int ua = ks * 2 + aUoff;
            const int kk = ks * 16 + bRowIn;
            const int u0 = wn * 8 + bUoff;
            ldm_x4(af[0], pa + ((wm * 64 + aRowIn) * 8 + (ua ^ ((wm * 64 + aRowIn) & 7))) * 8);
            ldm_x4(af[1], pa + ((wm * 64 + 16 + aRowIn) * 8 + (ua ^ ((wm * 64 + 16 + aRowIn) & 7))) * 8);
            ldm_x4_t(bf[0], pb + (kk * 16 + (u0 ^ (kk & 7))) * 8);
            ldm_x4(af[2], pa + ((wm * 64 + 32 + aRowIn) * 8 + (ua ^ ((wm * 64 + 32 + aRowIn) & 7))) * 8);
            ldm_x4(af[3], pa + ((wm * 64 + 48 + aRowIn) * 8 + (ua ^ ((wm * 64 + 48 + aRowIn) & 7))) * 8);
            ldm_x4_t(bf[1], pb + (kk * 16 + ((u0 + 2) ^ (kk & 7))) * 8);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) mma16816(acc[i][j], af[i], &bf[j >> 1][(j & 1) * 2]);
            ldm_x4_t(bf[2], pb + (kk * 16 + ((u0 + 4) ^ (kk & 7))) * 8);
            ldm_x4_t(bf[3], pb + (kk * 16 + ((u0 + 6) ^ (kk & 7))) * 8);
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 4; j < 8; ++j) mma16816(acc[i][j], af[i], &bf[j >> 1][(j & 1) * 2]);
        }
        st ^= 1;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row = bm + wm * 64 + i * 16 + (lane >> 2);
            const int col = bn + wn * 64 + j * 8 + (lane & 3) * 2;
            float* p0 = C + (std::size_t)row * N + col;
            float* p1 = p0 + 8 * (std::size_t)N;
            *reinterpret_cast<float2*>(p0) = make_float2(acc[i][j][0], acc[i][j][1]);
            *reinterpret_cast<float2*>(p1) = make_float2(acc[i][j][2], acc[i][j][3]);
        }
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_v1;
    static bool init = false;
    if (!init) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        init = true;
    }
    const int blocks = (M / BM) * (N / BN);
    gemm_kernel<<<blocks, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
