// FP16 x FP16 -> FP32 stream-K GEMM: mma.sync m16n8k16, ldmatrix with XOR swizzle,
// 4-stage cp.async pipeline, 128x256 tile (8 warps, 64x64 each). 142 blocks each take an
// equal contiguous share of the (tile, k-step) iterations; partial tiles are reduced by
// the last-arriving contributor of each tile.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gemm_sk {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 128, BN = 256, BK = 32;
constexpr int THREADS = 256;                  // 8 warps: 2 (M) x 4 (N), each 64x64 of C
constexpr int STAGES = 4;
constexpr int TILES_M = M / BM;               // 8
constexpr int TILES_N = N / BN;               // 4
constexpr int NTILES = TILES_M * TILES_N;     // 32
constexpr int KIT = K / BK;                   // 8192 k-steps per tile
constexpr int TOTAL = NTILES * KIT;           // 262144 iterations total
constexpr int NB = 142;                       // one block per SM
constexpr int W = (TOTAL + NB - 1) / NB;      // 1847 iterations per block (max)
constexpr int A_STAGE_BYTES = BM * BK * 2;    // 8 KB
constexpr int B_STAGE_BYTES = BK * BN * 2;    // 16 KB
constexpr int STAGE_BYTES = A_STAGE_BYTES + B_STAGE_BYTES;
constexpr int SMEM_BYTES = STAGES * STAGE_BYTES;
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "shape");
}  // namespace gemm_sk

// Per-block, per-segment (at most 2 tiles per block) partial tiles, and tile counters.
__device__ __align__(16) float g_ws[gemm_sk::NB][2][gemm_sk::BM * gemm_sk::BN];
__device__ unsigned int g_cnt[gemm_sk::NTILES];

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

__global__ void __launch_bounds__(gemm_sk::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gemm_sk;
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ unsigned int s_last;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2;   // rows wm*64
    const int wn = warp & 3;    // cols wn*64
    const int b = blockIdx.x;
    const int g_begin = b * W;
    const int g_end = min(TOTAL, g_begin + W);
    const int n_it = g_end - g_begin;
    const uint32_t sbase = smem_u32(smem);

    // Global iteration g -> tile t = g / KIT, k-step g % KIT.
    auto load_stage = [&](int s, int g) {
        const int t = g / KIT;
        const int kin = (g - t * KIT) * BK;
        const int m0 = (t / TILES_N) * BM, n0 = (t % TILES_N) * BN;
        const uint32_t sA = sbase + s * STAGE_BYTES;
        const uint32_t sB = sA + A_STAGE_BYTES;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int q = tid + i * THREADS;
            const int r = q >> 2, c = q & 3;
            cp_async16(sA + r * 64 + ((c ^ ((r >> 1) & 3)) << 4),
                       A + (size_t)(m0 + r) * K + kin + c * 8);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = tid + i * THREADS;
            const int r = q >> 5, cc = q & 31;
            cp_async16(sB + r * 512 + ((cc ^ (r & 7)) << 4),
                       B + (size_t)(kin + r) * N + n0 + cc * 8);
        }
    };

    float acc[4][8][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < n_it) load_stage(s, g_begin + s);
        cp_commit();
    }

    const int sw_a = ((lane & 15) >> 1) & 3;
    int seg = 0;
    for (int it = 0; it < n_it; ++it) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        if (it + STAGES - 1 < n_it) load_stage((it + STAGES - 1) & (STAGES - 1), g_begin + it + STAGES - 1);
        cp_commit();

        const int g = g_begin + it;
        const int s = it & (STAGES - 1);
        const uint32_t sA = sbase + s * STAGE_BYTES;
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

        const bool tile_end = (((g + 1) % KIT) == 0) || (it == n_it - 1);
        if (tile_end) {
            const int t = g / KIT;
            // Write this segment's partial tile.
            float* dst = &g_ws[b][seg][0];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    const int row = wm * 64 + mi * 16 + (lane >> 2);
                    const int col = wn * 64 + ni * 8 + (lane & 3) * 2;
                    *reinterpret_cast<float2*>(&dst[row * BN + col]) =
                        make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                    *reinterpret_cast<float2*>(&dst[(row + 8) * BN + col]) =
                        make_float2(acc[mi][ni][2], acc[mi][ni][3]);
                }
            seg++;
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                const int first = (t * KIT) / W;
                const int last = ((t + 1) * KIT - 1) / W;
                const unsigned int prev = atomicAdd(&g_cnt[t], 1u);
                s_last = (prev == (unsigned int)(last - first)) ? 1u : 0u;
            }
            __syncthreads();
            if (s_last) {
                __threadfence();
                const int first = (t * KIT) / W;
                const int last = ((t + 1) * KIT - 1) / W;
                const int tm = t / TILES_N, tn = t % TILES_N;
#pragma unroll 2
                for (int it2 = 0; it2 < (BM * BN / 4) / THREADS; ++it2) {
                    const int idx4 = tid + it2 * THREADS;
                    const int row = idx4 >> 6, c4 = idx4 & 63;
                    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
                    for (int bb = first; bb <= last; ++bb) {
                        const int slot = ((bb * W) / KIT == t) ? 0 : 1;
                        const float4 v = __ldcg(reinterpret_cast<const float4*>(
                            &g_ws[bb][slot][row * BN + c4 * 4]));
                        sum.x += v.x;
                        sum.y += v.y;
                        sum.z += v.z;
                        sum.w += v.w;
                    }
                    *reinterpret_cast<float4*>(C + (size_t)(tm * BM + row) * N + tn * BN + c4 * 4) = sum;
                }
                if (tid == 0) g_cnt[t] = 0u;
            }
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int ni = 0; ni < 8; ++ni)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[mi][ni][e] = 0.f;
        }
    }
    cp_wait<0>();
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_sk;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES + 1024);
        attr_set = true;
    }
    gemm_kernel<<<NB, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
