#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gemm_baseline {
constexpr int M = 8192, N = 28672, K = 8192;
constexpr int BM = 128, BN = 256, BK = 32, THREADS = 256, PRODUCER_THREADS = 32, STAGES = 4;
constexpr int CTA_THREADS = THREADS + PRODUCER_THREADS;  // 8 consumer warps + 1 producer warp
constexpr int A_STAGE_BYTES = BM * BK * 2;               // 8 KB
constexpr int B_STAGE_BYTES = BK * BN * 2;               // 16 KB
constexpr int STAGE_BYTES = A_STAGE_BYTES + B_STAGE_BYTES;
constexpr int BAR_BYTES = 2 * STAGES * 8;                // full[] and empty[] mbarriers
constexpr int SMEM_BYTES = STAGES * STAGE_BYTES + BAR_BYTES + 128;  // +128 for manual alignment
constexpr int GROUP_M = 8;
constexpr int M_TILES = M / BM, N_TILES = N / BN;
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "shape must be tile multiple");
}  // namespace gemm_baseline

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
// Per-lane cp.async completion arrives on an mbarrier (no pending-count increment).
__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];\n" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" ::"r"(bar) : "memory");
}
// test_wait is available on sm_80+ (try_wait requires sm_90).
__device__ __forceinline__ bool mbar_test_wait(uint32_t bar, uint32_t parity) {
    uint32_t ok;
    asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok)
                 : "r"(bar), "r"(parity)
                 : "memory");
    return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    while (!mbar_test_wait(bar, parity)) {
    }
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr)
                 : "memory");
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr)
                 : "memory");
}
__device__ __forceinline__ void mma_16816(float* d, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// C[M,N] = A[M,K] * B[K,N], row-major, FP16 inputs, FP32 accumulate.
// 128x256x32 block tile. Warp-specialized: warp 8 is a producer that issues cp.async
// into a 4-stage ring and signals full[] mbarriers; warps 0-7 are consumers (64x64 each)
// that wait on full[], run mma.sync m16n8k16 from XOR-swizzled ldmatrix tiles, and release
// slots via empty[] mbarrier arrivals. No block-wide barrier in the main loop.
__global__ void __launch_bounds__(gemm_baseline::CTA_THREADS, 1) gemm_kernel(const __half* __restrict__ A,
                                                                           const __half* __restrict__ B,
                                                                           float* __restrict__ C) {
    using namespace gemm_baseline;
    extern __shared__ unsigned char smem_raw[];
    const uint32_t smem = (__cvta_generic_to_shared(smem_raw) + 127u) & ~127u;
    const uint32_t full_bar = smem + STAGES * STAGE_BYTES;   // full[s] at +8*s
    const uint32_t empty_bar = full_bar + STAGES * 8;        // empty[s] at +8*s

    const int b = blockIdx.x;
    const int grp = b / (GROUP_M * N_TILES);
    const int m_tile = grp * GROUP_M + (b % GROUP_M);
    const int n_tile = (b % (GROUP_M * N_TILES)) / GROUP_M;
    const int bm = m_tile * BM, bn = n_tile * BN;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int KT = K / BK;

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(full_bar + s * 8, 32);   // one arrival per producer lane
            mbar_init(empty_bar + s * 8, 8);   // one arrival per consumer warp
        }
    }
    __syncthreads();

    if (warp == THREADS / 32) {
        // Producer warp: fill ring slots as they are released.
        for (int kt = 0; kt < KT; ++kt) {
            const int slot = kt % STAGES;
            if (kt >= STAGES) mbar_wait(empty_bar + slot * 8, ((kt / STAGES) - 1) & 1);
            const uint32_t sA = smem + slot * STAGE_BYTES;
            const uint32_t sB = sA + A_STAGE_BYTES;
            const int k0 = kt * BK;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int id = lane + i * 32;
                const int r = id >> 2, c = id & 3;
                cp_async16(sA + r * 64 + ((c ^ ((r >> 1) & 3)) << 4),
                           A + static_cast<std::size_t>(bm + r) * K + k0 + c * 8);
            }
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                const int id = lane + i * 32;
                const int r = id >> 5, c = id & 31;
                cp_async16(sB + r * 512 + ((c ^ (r & 7)) << 4),
                           B + static_cast<std::size_t>(k0 + r) * N + bn + c * 8);
            }
            cp_async_mbar_arrive(full_bar + slot * 8);
        }
        return;
    }

    // Consumer warps.
    const int wm = warp >> 2, wn = warp & 3;

    float acc[4][8][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int t = 0; t < 4; ++t) acc[i][j][t] = 0.0f;

    for (int kt = 0; kt < KT; ++kt) {
        const int slot = kt % STAGES;
        mbar_wait(full_bar + slot * 8, (kt / STAGES) & 1);
        const uint32_t sA = smem + slot * STAGE_BYTES;
        const uint32_t sB = sA + A_STAGE_BYTES;
#pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks) {
            uint32_t a[4][4];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r = wm * 64 + mi * 16 + (lane & 15);
                const int c = ks * 2 + (lane >> 4);
                ldmatrix_x4(a[mi], sA + r * 64 + ((c ^ ((r >> 1) & 3)) << 4));
            }
            uint32_t bf[8][2];
#pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                const int k = ks * 16 + (lane & 15);
                const int c = wn * 8 + nj * 2 + (lane >> 4);
                uint32_t r4[4];
                ldmatrix_x4_trans(r4, sB + k * 512 + ((c ^ (k & 7)) << 4));
                bf[2 * nj][0] = r4[0];
                bf[2 * nj][1] = r4[1];
                bf[2 * nj + 1][0] = r4[2];
                bf[2 * nj + 1][1] = r4[3];
            }
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    float* d = acc[mi][ni];
                    const uint32_t* av = a[mi];
                    const uint32_t* bv = bf[ni];
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                                 : "r"(av[0]), "r"(av[1]), "r"(av[2]), "r"(av[3]), "r"(bv[0]), "r"(bv[1]));
                }
        }
        // All ldmatrix of this slot are consumed by the mma above; release it.
        __syncwarp();
        if (lane == 0) mbar_arrive(empty_bar + slot * 8);
    }

    const int rbase = bm + wm * 64 + (lane >> 2);
    const int cbase = bn + wn * 64 + (lane & 3) * 2;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int r = rbase + mi * 16, c = cbase + ni * 8;
            *reinterpret_cast<float2*>(C + static_cast<std::size_t>(r) * N + c) =
                make_float2(acc[mi][ni][0], acc[mi][ni][1]);
            *reinterpret_cast<float2*>(C + static_cast<std::size_t>(r + 8) * N + c) =
                make_float2(acc[mi][ni][2], acc[mi][ni][3]);
        }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_baseline;
    cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    const dim3 grid(M_TILES * N_TILES);
    gemm_kernel<<<grid, CTA_THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
