// FP16 x FP16 -> FP32 split-K GEMM, hybrid balancing: 128 main blocks (uniform split, 931 of
// 1024 k-steps each) + 14 tail blocks that take the 128 leftover 93-step pieces. Fills all 142 SMs
// while keeping the same-k lockstep reuse of the uniform split. mma.sync m16n8k16, ldmatrix with
// XOR swizzle, 2-stage cp.async pipeline with BK=64, 128x256 tile (8 warps of 64x64).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gemm_hy {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 128, BN = 256, BK = 64;
constexpr int THREADS = 256;                    // 8 warps: 2 (M) x 4 (N), each 64x64
constexpr int STAGES = 2;
constexpr int TILES_M = M / BM;                 // 8
constexpr int TILES_N = N / BN;                 // 4
constexpr int NT = TILES_M * TILES_N;           // 32 output tiles
constexpr int KSTEPS = K / BK;                  // 4096 k-steps per tile
constexpr int SPLITS = 4;
constexpr int PIECE = KSTEPS / SPLITS;          // 1024 k-steps per split piece
constexpr int MAIN_LEN = 931;                   // main-block k-steps per piece
constexpr int TAIL_LEN = PIECE - MAIN_LEN;      // 93 leftover k-steps per piece
constexpr int NMAIN = NT * SPLITS / SPLITS * SPLITS / SPLITS * 4;  // 128 main blocks (32 tiles x 4 splits)
constexpr int NTAIL = 14;                       // tail blocks (128 pieces over 14 blocks)
constexpr int NB = NMAIN + NTAIL;               // 142 = number of SMs
constexpr int SLOTS = 2 * SPLITS;               // 8 partial contributions per tile
constexpr int A_STAGE_BYTES = BM * BK * 2;      // 16 KB
constexpr int B_STAGE_BYTES = BK * BN * 2;      // 32 KB
constexpr int STAGE_BYTES = A_STAGE_BYTES + B_STAGE_BYTES;
constexpr int SMEM_BYTES = STAGES * STAGE_BYTES;
static_assert(M % BM == 0 && N % BN == 0 && K % (SPLITS * BK) == 0, "shape");
static_assert(NMAIN == 128 && NTAIL * 10 >= SPLITS * NT && 10 * TAIL_LEN <= MAIN_LEN, "balance");
}  // namespace gemm_hy

__device__ __align__(16) float g_part[gemm_hy::NT][gemm_hy::SLOTS][gemm_hy::BM * gemm_hy::BN];
__device__ unsigned int g_cnt[gemm_hy::NT];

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

__global__ void __launch_bounds__(gemm_hy::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gemm_hy;
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ unsigned int s_last;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2;   // rows wm*64
    const int wn = warp & 3;    // cols wn*64
    const int b = blockIdx.x;
    const bool is_main = b < NMAIN;
    const int j = b - NMAIN;
    const int tail_start = is_main ? 0 : ((j < 2) ? 10 * j : 20 + 9 * (j - 2));
    const int tail_cnt = is_main ? 0 : ((j < 2) ? 10 : 9);
    const int n_it = is_main ? MAIN_LEN : tail_cnt * TAIL_LEN;
    const uint32_t sbase = smem_u32(smem);

    // Iteration u -> (output tile t, global k-step ks, partial slot).
    auto map_iter = [&](int u, int& t, int& ks, int& slot) {
        if (is_main) {
            const int z = b >> 5;
            t = b & 31;
            ks = z * PIECE + u;
            slot = z;
        } else {
            const int seg = u / TAIL_LEN;
            const int step = u - seg * TAIL_LEN;
            const int p = tail_start + seg;
            const int z = p >> 5;
            t = p & 31;
            ks = z * PIECE + MAIN_LEN + step;
            slot = SPLITS + z;
        }
    };

    auto load_stage = [&](int s, int t, int ks) {
        const uint32_t sA = sbase + s * STAGE_BYTES;
        const uint32_t sB = sA + A_STAGE_BYTES;
        const int m0 = (t >> 2) * BM, n0 = (t & 3) * BN;
        const int k0 = ks * BK;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = tid + i * THREADS;
            const int r = q >> 3, c = q & 7;
            cp_async16(sA + r * 128 + ((c ^ (r & 7)) << 4),
                       A + (size_t)(m0 + r) * K + k0 + c * 8);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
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
        for (int jj = 0; jj < 8; ++jj)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][jj][e] = 0.f;

    {
        int t, ks, slot;
        map_iter(0, t, ks, slot);
        load_stage(0, t, ks);
    }
    cp_commit();

    for (int u = 0; u < n_it; ++u) {
        cp_wait<0>();
        __syncthreads();
        if (u + 1 < n_it) {
            int t, ks, slot;
            map_iter(u + 1, t, ks, slot);
            load_stage((u + 1) & 1, t, ks);
        }
        cp_commit();

        const int s = u & 1;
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
                ldsm_x4(sA + row * 128 + ((chunk ^ (lane & 7)) << 4), af[mi]);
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

        const bool seg_end = is_main ? (u == n_it - 1) : (((u + 1) % TAIL_LEN) == 0);
        if (seg_end) {
            int t, ks, slot;
            map_iter(u, t, ks, slot);
            float* dst = &g_part[t][slot][0];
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
            __threadfence();
            __syncthreads();
            if (tid == 0) {
                const unsigned int prev = atomicAdd(&g_cnt[t], 1u);
                s_last = (prev == (unsigned int)(SLOTS - 1)) ? 1u : 0u;
            }
            __syncthreads();
            if (s_last) {
                __threadfence();
                const int tm = t >> 2, tn = t & 3;
#pragma unroll 2
                for (int it2 = 0; it2 < (BM * BN / 4) / THREADS; ++it2) {
                    const int idx4 = tid + it2 * THREADS;
                    const int row = idx4 >> 6, c4 = idx4 & 63;
                    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                    for (int s2 = 0; s2 < SLOTS; ++s2) {
                        const float4 v = __ldcg(reinterpret_cast<const float4*>(
                            &g_part[t][s2][row * BN + c4 * 4]));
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
    using namespace gemm_hy;
    static bool attr_set = false;
    if (!attr_set) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES + 1024);
        attr_set = true;
    }
    gemm_kernel<<<NB, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
