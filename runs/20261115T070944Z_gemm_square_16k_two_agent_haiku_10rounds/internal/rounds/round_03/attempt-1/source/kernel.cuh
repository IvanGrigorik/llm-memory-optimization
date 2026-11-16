// FP16 x FP16 -> FP32 GEMM: mma.sync m16n8k16 + ldmatrix on a 128x256x32 block tile.
// Warp-specialized: 8 consumer warps (64x64 each) + 1 producer warp issuing cp.async,
// 4-stage smem ring synchronized with mbarriers (full/empty), XOR-swizzled smem (conflict-free ldmatrix).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gemm_baseline {
constexpr int M = 16384, N = 16384, K = 16384;  // the only shape this kernel must handle
constexpr int BM = 128, BN = 256, BK = 32, CONSUMERS = 256, THREADS = 288, STAGES = 4;
constexpr int A_STAGE_BYTES = BM * BK * 2;  // 8 KB, rows of 64 B
constexpr int B_STAGE_BYTES = BK * BN * 2;  // 16 KB, rows of 512 B
constexpr int STAGE_BYTES = A_STAGE_BYTES + B_STAGE_BYTES;
constexpr uint32_t PIPE_BYTES = STAGES * STAGE_BYTES;  // 96 KB
constexpr size_t SMEM_BYTES = size_t(PIPE_BYTES) + 64;  // + mbarriers
constexpr int MT = M / BM, NT = N / BN, GROUP = 8;
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "shape must be tile multiple");
static_assert(MT % GROUP == 0, "grouping needs MT multiple of GROUP");
}  // namespace gemm_baseline

__device__ __forceinline__ void cp_async16(uint32_t s, const void* g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(g) : "memory");
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    asm volatile("{\n.reg .pred P1;\nLAB_WAIT:\n"
                 "mbarrier.test_wait.parity.shared.b64 P1, [%0], %1;\n"
                 "@P1 bra DONE;\nbra LAB_WAIT;\nDONE:\n}" ::"r"(bar),
                 "r"(parity)
                 : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(bar) : "memory");
}

__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void mma_16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__global__ void __launch_bounds__(gemm_baseline::THREADS, 1) gemm_kernel(const __half* __restrict__ A,
                                                                         const __half* __restrict__ B,
                                                                         float* __restrict__ C) {
    using namespace gemm_baseline;
    extern __shared__ __align__(256) unsigned char smem_raw[];
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    const uint32_t full_base = smem_base + PIPE_BYTES;       // full[s] at +8s
    const uint32_t empty_base = full_base + 32;              // empty[s] at +8s

    // Grouped raster: consecutive blocks share a band of A row-tiles.
    const int bid = blockIdx.x;
    const int per_group = GROUP * NT;
    const int first_m = (bid / per_group) * GROUP;
    const int rem = bid % per_group;
    const int bm = (first_m + rem % GROUP) * BM;
    const int bn = (rem / GROUP) * BN;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    constexpr int KT = K / BK;

    if (tid == 0) {
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(full_base + 8 * s, 32);            // 32 producer lanes arrive via cp.async
            mbar_init(empty_base + 8 * s, CONSUMERS / 32);  // one arrive per consumer warp
        }
    }
    __syncthreads();

    if (warp == CONSUMERS / 32) {
        // Producer warp: streams K-tiles into the smem ring with cp.async.
        const int pt = lane;
        #pragma unroll 1
        for (int kt = 0; kt < KT; ++kt) {
            const int s = kt % STAGES, u = kt / STAGES;
            mbar_wait(empty_base + 8 * s, (u & 1) ^ 1);
            const uint32_t as = smem_base + s * STAGE_BYTES;
            const uint32_t bs = as + A_STAGE_BYTES;
            const int k0 = kt * BK;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {  // A: 128 rows x 4 chunks, 16 per lane
                const int r = (pt >> 2) + 8 * i, cc = pt & 3;
                cp_async16(as + r * 64 + ((cc ^ ((r >> 1) & 3)) << 4),
                           A + static_cast<size_t>(bm + r) * K + k0 + cc * 8);
            }
            #pragma unroll
            for (int i = 0; i < 32; ++i) {  // B: 32 rows x 32 chunks, one row per iteration
                cp_async16(bs + i * 512 + ((pt ^ (i & 7)) << 4),
                           B + static_cast<size_t>(k0 + i) * N + bn + pt * 8);
            }
            cp_async_mbar_arrive(full_base + 8 * s);
        }
        return;
    }

    // Consumer warps: 2 x 4 warps, each 64 x 64.
    const int wm = warp >> 2, wn = warp & 3;

    float acc[4][8][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

    // Per-lane ldmatrix offsets.
    const int a_row = wm * 64 + (lane & 15);
    const int a_sw = ((lane & 15) >> 1) & 3;
    const int a_kc = lane >> 4;
    const int b_k = lane & 15;
    const int b_sw = lane & 7;
    const int b_nc = wn * 8 + (lane >> 4);

    #pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        const int s = kt % STAGES, u = kt / STAGES;
        mbar_wait(full_base + 8 * s, u & 1);
        const uint32_t as = smem_base + s * STAGE_BYTES;
        const uint32_t bs = as + A_STAGE_BYTES;
        #pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t a[4][4];
            uint32_t b[8][2];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int row = a_row + mi * 16;
                ldsm_x4(a[mi], as + row * 64 + ((((kk >> 3) + a_kc) ^ a_sw) << 4));
            }
            #pragma unroll
            for (int nj = 0; nj < 4; ++nj) {
                uint32_t r[4];
                const int k = kk + b_k;
                const int nc = b_nc + nj * 2;
                ldsm_x4_t(r, bs + k * 512 + ((nc ^ b_sw) << 4));
                b[2 * nj][0] = r[0];
                b[2 * nj][1] = r[1];
                b[2 * nj + 1][0] = r[2];
                b[2 * nj + 1][1] = r[3];
            }
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) mma_16816(acc[mi][ni], a[mi], b[ni]);
        }
        // Release the stage to the producer once this warp's ldmatrix/mma reads are done.
        __syncwarp();
        if (lane == 0) mbar_arrive(empty_base + 8 * s);
    }

    // Epilogue: direct float2 stores (each row segment is 32 B, fully used).
    const int gr = bm + wm * 64 + (lane >> 2);
    const int gc = bn + wn * 64 + (lane & 3) * 2;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            float* p = C + static_cast<size_t>(gr + mi * 16) * N + gc + ni * 8;
            *reinterpret_cast<float2*>(p) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
            *reinterpret_cast<float2*>(p + static_cast<size_t>(8) * N) =
                make_float2(acc[mi][ni][2], acc[mi][ni][3]);
        }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_baseline;
    cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(SMEM_BYTES));
    const dim3 grid(MT * NT);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
