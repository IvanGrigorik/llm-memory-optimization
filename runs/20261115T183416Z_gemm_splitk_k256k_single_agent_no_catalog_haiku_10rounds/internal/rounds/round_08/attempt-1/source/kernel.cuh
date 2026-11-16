// FP16 x FP16 -> FP32 split-K GEMM: mma.sync m16n8k16, ldmatrix with XOR swizzle,
// 4-stage cp.async pipeline with BK=32 (deeper prefetch, 96 KB smem), 128x256 tile
// (8 warps, 64x64 each), split-K=4 with last-block reduction. Main loop unrolled by 4 so
// stage indices are compile-time constants.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gemm_splitk {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 128, BN = 256, BK = 32;
constexpr int THREADS = 256;                  // 8 warps: 2 (M) x 4 (N), each 64x64 of C
constexpr int STAGES = 4;
constexpr int SPLITS = 4;
constexpr int KSPLIT = K / SPLITS;            // 65536 per block
constexpr int KT = KSPLIT / BK;               // 2048 k-steps (multiple of 4)
constexpr int A_STAGE_BYTES = BM * BK * 2;    // 8 KB: rows of 64 B, swizzled
constexpr int B_STAGE_BYTES = BK * BN * 2;    // 16 KB: rows of 512 B, swizzled
constexpr int STAGE_BYTES = A_STAGE_BYTES + B_STAGE_BYTES;
constexpr int SMEM_BYTES = STAGES * STAGE_BYTES;   // 96 KB
constexpr int TILES = (M / BM) * (N / BN);
static_assert(M % BM == 0 && N % BN == 0 && K % (SPLITS * BK) == 0 && KT % STAGES == 0, "shape");
}  // namespace gemm_splitk

__device__ __align__(16) float g_partial[gemm_splitk::SPLITS][gemm_splitk::M * gemm_splitk::N];
__device__ unsigned int g_tile_count[gemm_splitk::TILES];

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int NPEND>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(NPEND)); }

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t* r) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t* r) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void mma_16816(float (&c)[4], const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__global__ void __launch_bounds__(gemm_splitk::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gemm_splitk;
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ unsigned int s_last;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2;   // rows wm*64
    const int wn = warp & 3;    // cols wn*64
    const int n0 = blockIdx.x * BN, m0 = blockIdx.y * BM, z = blockIdx.z;
    const int kbase = z * KSPLIT;
    const uint32_t sbase = smem_u32(smem);

    auto load_stage = [&](int s, int kt) {
        const uint32_t sA = sbase + s * STAGE_BYTES;
        const uint32_t sB = sA + A_STAGE_BYTES;
        const int k0 = kbase + kt * BK;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int q = tid + i * THREADS;
            const int r = q >> 2, c = q & 3;
            cp_async16(sA + r * 64 + ((c ^ ((r >> 1) & 3)) << 4),
                       A + (size_t)(m0 + r) * K + k0 + c * 8);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = tid + i * THREADS;
            const int r = q >> 5, cc = q & 31;
            cp_async16(sB + r * 512 + ((cc ^ (r & 7)) << 4),
                       B + (size_t)(k0 + r) * N + n0 + cc * 8);
        }
    };

    float acc[4][8][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    const int sw_a = ((lane & 15) >> 1) & 3;

    // One k-step on stage S: wait for its data, prefetch kt+STAGES-1 into the stage
    // computed last iteration, then run the MMAs.
    auto step = [&](const int S, const int kt) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        if (kt + STAGES - 1 < KT) load_stage((S + STAGES - 1) % STAGES, kt + STAGES - 1);
        cp_commit();

        const uint32_t sA = sbase + S * STAGE_BYTES;
        const uint32_t sB = sA + A_STAGE_BYTES;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t af[4][4];
            uint32_t bf[8][2];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int row = wm * 64 + mi * 16 + (lane & 15);
                const int chunk = (kk >> 3) + (lane >> 4);
                ldsm_x4(sA + row * 64 + ((chunk ^ sw_a) << 4), af[mi]);
            }
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int k = kk + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int cc = wn * 8 + p * 2 + (lane >> 4);
                uint32_t r[4];
                ldsm_x4_t(sB + k * 512 + ((cc ^ (lane & 7)) << 4), r);
                bf[2 * p][0] = r[0];
                bf[2 * p][1] = r[1];
                bf[2 * p + 1][0] = r[2];
                bf[2 * p + 1][1] = r[3];
            }
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) mma_16816(acc[mi][ni], af[mi], bf[ni]);
        }
    };

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        load_stage(s, s);
        cp_commit();
    }
    for (int kt = 0; kt < KT; kt += STAGES) {
        step(0, kt);
        step(1, kt + 1);
        step(2, kt + 2);
        step(3, kt + 3);
    }
    cp_wait<0>();

    // Write this split's partial tile (fp32).
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int row = m0 + wm * 64 + mi * 16 + (lane >> 2);
            const int col = n0 + wn * 64 + ni * 8 + (lane & 3) * 2;
            *reinterpret_cast<float2*>(&g_partial[z][row * N + col]) =
                make_float2(acc[mi][ni][0], acc[mi][ni][1]);
            *reinterpret_cast<float2*>(&g_partial[z][(row + 8) * N + col]) =
                make_float2(acc[mi][ni][2], acc[mi][ni][3]);
        }

    // Last-arriving split block reduces the tile into C.
    const int tile = blockIdx.y * gridDim.x + blockIdx.x;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned int prev = atomicAdd(&g_tile_count[tile], 1u);
        s_last = (prev == SPLITS - 1) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

#pragma unroll 2
    for (int it = 0; it < (BM * BN / 4) / THREADS; ++it) {
        const int idx4 = tid + it * THREADS;
        const int row = idx4 >> 6, c4 = idx4 & 63;
        const size_t off = (size_t)(m0 + row) * N + n0 + c4 * 4;
        float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int z2 = 0; z2 < SPLITS; ++z2) {
            const float4 v = __ldcg(reinterpret_cast<const float4*>(&g_partial[z2][off]));
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
            sum.w += v.w;
        }
        *reinterpret_cast<float4*>(C + off) = sum;
    }
    if (tid == 0) g_tile_count[tile] = 0u;
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_splitk;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES + 1024);
        attr_set = true;
    }
    const dim3 grid(N / BN, M / BM, SPLITS);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
