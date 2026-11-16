// Multistage cp.async + ldmatrix tensor-core GEMM for one fixed FP16 shape. Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gemm_v1 {
constexpr int M = 8192, N = 28672, K = 8192;   // the only shape
constexpr int BM = 128, BN = 128, BK = 32;
constexpr int STAGES = 3;
constexpr int THREADS = 256;                   // 8 warps in a 2x4 layout
constexpr int GROUP_M = 16;                    // rasterization group along M
constexpr int NUM_K = K / BK;
constexpr int A_STAGE = BM * BK;               // halfs per A stage
constexpr int B_STAGE = BK * BN;               // halfs per B stage

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int NN>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(NN) : "memory"); }

__device__ __forceinline__ void ldm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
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

// C[M,N] = A[M,K] * B[K,N], row-major. Block tile 128x128x32, 3-stage cp.async pipeline,
// XOR-swizzled shared tiles read with ldmatrix (conflict-free), warp tile 64x32 via m16n8k16 mma.
__global__ void __launch_bounds__(gemm_v1::THREADS, 2)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gemm_v1;
    __shared__ __align__(16) __half sA[STAGES * A_STAGE];
    __shared__ __align__(16) __half sB[STAGES * B_STAGE];

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;

    // grouped rasterization: GROUP_M M-blocks per group, walk N inside the group (L2 reuse)
    const int num_n = N / BN;
    const int gsz = GROUP_M * num_n;
    const int gid = blockIdx.x / gsz;
    const int rem = blockIdx.x - gid * gsz;
    const int bm = (gid * GROUP_M + (rem % GROUP_M)) * BM;
    const int bn = (rem / GROUP_M) * BN;

    // copy coordinates (tile-local), 2 x 16 B per thread per stage
    const int aR0 = tid >> 2, aU0 = tid & 3;
    const int aR1 = (tid + THREADS) >> 2, aU1 = (tid + THREADS) & 3;
    const int aS0 = aR0 * 4 + (aU0 ^ ((aR0 >> 1) & 3));
    const int aS1 = aR1 * 4 + (aU1 ^ ((aR1 >> 1) & 3));
    const __half* aG0 = A + (std::size_t)(bm + aR0) * K + aU0 * 8;
    const __half* aG1 = A + (std::size_t)(bm + aR1) * K + aU1 * 8;

    const int bK0 = tid >> 4, bU0 = tid & 15;
    const int bK1 = (tid + THREADS) >> 4, bU1 = (tid + THREADS) & 15;
    const int bS0 = bK0 * 16 + (bU0 ^ (bK0 & 7));
    const int bS1 = bK1 * 16 + (bU1 ^ (bK1 & 7));
    const __half* bG0 = B + (std::size_t)bK0 * N + bn + bU0 * 8;
    const __half* bG1 = B + (std::size_t)bK1 * N + bn + bU1 * 8;

    auto load = [&](int kt, int stage) {
        __half* pa = sA + stage * A_STAGE;
        __half* pb = sB + stage * B_STAGE;
        cp_async16(pa + aS0 * 8, aG0 + (std::size_t)kt * BK);
        cp_async16(pa + aS1 * 8, aG1 + (std::size_t)kt * BK);
        cp_async16(pb + bS0 * 8, bG0 + (std::size_t)kt * BK * N);
        cp_async16(pb + bS1 * 8, bG1 + (std::size_t)kt * BK * N);
    };

    float acc[4][4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
      #pragma unroll
      for (int j = 0; j < 4; ++j)
        #pragma unroll
        for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    load(0, 0); cp_commit();
    load(1, 1); cp_commit();

    // ldmatrix lane offsets (loop invariant).
    // A: lanes 0-15 -> rows 0-15 at the low k-half, lanes 16-31 -> same rows at the high k-half,
    //    so reg0..3 = {m, m+8} x {k-lo, k-hi}, the order mma.m16n8k16 expects.
    // B: lanes 0-7 -> k 0-7, 8-15 -> k 8-15, 16-31 -> same with n + 8.
    const int aRowIn = lane & 15;
    const int aUoff = (lane >> 4) & 1;
    const int bRowIn = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int bUoff = (lane >> 4) & 1;

    int st = 0;
    for (int kt = 0; kt < NUM_K; ++kt) {
        cp_wait<1>();
        __syncthreads();
        int ld = st + 2; if (ld >= STAGES) ld -= STAGES;
        if (kt + 2 < NUM_K) load(kt + 2, ld);
        cp_commit();

        const __half* pa = sA + st * A_STAGE;
        const __half* pb = sB + st * B_STAGE;

        #pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks) {
            uint32_t af[4][4];
            uint32_t bf[4][2];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int R = wm * 64 + i * 16 + aRowIn;
                const int u = ks * 2 + aUoff;
                const int unit = R * 4 + (u ^ ((R >> 1) & 3));
                ldm_x4(af[i][0], af[i][1], af[i][2], af[i][3], pa + unit * 8);
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int kk = ks * 16 + bRowIn;
                const int u = wn * 4 + j * 2 + bUoff;
                const int unit = kk * 16 + (u ^ (kk & 7));
                ldm_x4_t(bf[j * 2][0], bf[j * 2][1], bf[j * 2 + 1][0], bf[j * 2 + 1][1], pb + unit * 8);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) mma16816(acc[i][j], af[i], bf[j]);
        }
        st = (st + 1 == STAGES) ? 0 : st + 1;
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = bm + wm * 64 + i * 16 + (lane >> 2);
            const int col = bn + wn * 32 + j * 8 + (lane & 3) * 2;
            float* p0 = C + (std::size_t)row * N + col;
            float* p1 = p0 + 8 * (std::size_t)N;
            *reinterpret_cast<float2*>(p0) = make_float2(acc[i][j][0], acc[i][j][1]);
            *reinterpret_cast<float2*>(p1) = make_float2(acc[i][j][2], acc[i][j][3]);
        }
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_v1;
    const int blocks = (M / BM) * (N / BN);
    gemm_kernel<<<blocks, THREADS, 0, stream>>>(A, B, C);
}
