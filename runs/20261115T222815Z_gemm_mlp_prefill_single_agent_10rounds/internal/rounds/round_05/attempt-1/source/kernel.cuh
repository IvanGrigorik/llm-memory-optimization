// Multistage cp.async + ldmatrix tensor-core GEMM for one fixed FP16 shape. Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gemm_v1 {
constexpr int M = 8192, N = 28672, K = 8192;   // the only shape
constexpr int BM = 256, BN = 128, BK = 32;
constexpr int STAGES = 4;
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

// C[M,N] = A[M,K] * B[K,N], row-major. Block tile 256x128x32, 4-stage cp.async pipeline,
// XOR-swizzled shared tiles read with ldmatrix (conflict-free), warp tile 64x64 via m16n8k16 mma.
// Both k16 halves of a stage have their fragments loaded up front so ldmatrix latency hides
// behind the 64 mma of the tile.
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

    // copy coordinates (tile-local): 4 x 16 B for A, 2 x 16 B for B per thread
    const int aU = tid & 3;
    const int aR0 = tid >> 2, aR1 = (tid + THREADS) >> 2;
    const int aR2 = (tid + 2 * THREADS) >> 2, aR3 = (tid + 3 * THREADS) >> 2;
    const int aS0 = aR0 * 4 + (aU ^ ((aR0 >> 1) & 3));
    const int aS1 = aR1 * 4 + (aU ^ ((aR1 >> 1) & 3));
    const int aS2 = aR2 * 4 + (aU ^ ((aR2 >> 1) & 3));
    const int aS3 = aR3 * 4 + (aU ^ ((aR3 >> 1) & 3));
    const __half* aG0 = A + (std::size_t)(bm + aR0) * K + aU * 8;
    const __half* aG1 = A + (std::size_t)(bm + aR1) * K + aU * 8;
    const __half* aG2 = A + (std::size_t)(bm + aR2) * K + aU * 8;
    const __half* aG3 = A + (std::size_t)(bm + aR3) * K + aU * 8;

    const int bU = tid & 15;
    const int bK0 = tid >> 4, bK1 = (tid + THREADS) >> 4;
    const int bS0 = bK0 * 16 + (bU ^ (bK0 & 7));
    const int bS1 = bK1 * 16 + (bU ^ (bK1 & 7));
    const __half* bG0 = B + (std::size_t)bK0 * N + bn + bU * 8;
    const __half* bG1 = B + (std::size_t)bK1 * N + bn + bU * 8;

    auto load = [&](int kt, int stage) {
        __half* pa = sA + stage * A_STAGE;
        __half* pb = sB + stage * B_STAGE;
        const std::size_t ko = (std::size_t)kt * BK;
        cp_async16(pa + aS0 * 8, aG0 + ko);
        cp_async16(pa + aS1 * 8, aG1 + ko);
        cp_async16(pa + aS2 * 8, aG2 + ko);
        cp_async16(pa + aS3 * 8, aG3 + ko);
        const std::size_t kb = ko * N;
        cp_async16(pb + bS0 * 8, bG0 + kb);
        cp_async16(pb + bS1 * 8, bG1 + kb);
    };

    float acc[4][8][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      #pragma unroll
      for (int j = 0; j < 8; ++j)
        #pragma unroll
        for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    #pragma unroll
    for (int p = 0; p < STAGES - 1; ++p) { load(p, p); cp_commit(); }

    // ldmatrix lane offsets (loop invariant): A regs come out as {m, m+8} x {k-lo, k-hi}.
    const int aRowIn = lane & 15;
    const int aUoff = (lane >> 4) & 1;
    const int bRowIn = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int bUoff = (lane >> 4) & 1;
    // shared-memory offsets of this lane's fragment rows, per k16 half and per n pair
    const int aUnit0 = (wm * 64 + aRowIn) * 4 + (aUoff ^ (((wm * 64 + aRowIn) >> 1) & 3));
    const int aUnit1 = (wm * 64 + 16 + aRowIn) * 4 + (aUoff ^ (((wm * 64 + 16 + aRowIn) >> 1) & 3));
    const int aUnit2 = (wm * 64 + 32 + aRowIn) * 4 + (aUoff ^ (((wm * 64 + 32 + aRowIn) >> 1) & 3));
    const int aUnit3 = (wm * 64 + 48 + aRowIn) * 4 + (aUoff ^ (((wm * 64 + 48 + aRowIn) >> 1) & 3));
    const int bUnit[4] = {
        (0 + bRowIn) * 16 + ((wn * 8 + 0 + bUoff) ^ ((0 + bRowIn) & 7)),
        (0 + bRowIn) * 16 + ((wn * 8 + 2 + bUoff) ^ ((0 + bRowIn) & 7)),
        (16 + bRowIn) * 16 + ((wn * 8 + 0 + bUoff) ^ ((16 + bRowIn) & 7)),
        (16 + bRowIn) * 16 + ((wn * 8 + 2 + bUoff) ^ ((16 + bRowIn) & 7))};

    int st = 0;
    for (int kt = 0; kt < NUM_K; ++kt) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        int ld = st + STAGES - 1; if (ld >= STAGES) ld -= STAGES;
        if (kt + STAGES - 1 < NUM_K) load(kt + STAGES - 1, ld);
        cp_commit();

        const __half* pa = sA + st * A_STAGE;
        const __half* pb = sB + st * B_STAGE;

        uint32_t af[2][4][4];
        uint32_t bf[2][8][2];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int au = ks * 2;
            ldm_x4(af[ks][0], pa + (aUnit0 + au) * 8);
            ldm_x4(af[ks][1], pa + (aUnit1 + au) * 8);
            ldm_x4(af[ks][2], pa + (aUnit2 + au) * 8);
            ldm_x4(af[ks][3], pa + (aUnit3 + au) * 8);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int base = (ks ? 2 : 0) + j;
                ldm_x4_t(&bf[ks][j * 2][0], pb + bUnit[base] * 8);
            }
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks)
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j) mma16816(acc[i][j], af[ks][i], bf[ks][j]);
        st = (st + 1 == STAGES) ? 0 : st + 1;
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
