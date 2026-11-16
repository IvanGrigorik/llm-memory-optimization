// FP16 x FP16 -> FP32 GEMM: mma.sync m16n8k16 + ldmatrix on a 128x256x32 block tile.
// 8 warps (64x64 each), 4-stage cp.async ring, XOR-swizzled smem for conflict-free ldmatrix.
// Producer-consumer: the stage read by tile kt is fully consumed (its kk=16 ldmatrix is issued before the barrier),
// so right after the kt barrier it is refilled with tile kt+4. Prefetch distance is 4 tiles and the barrier waits with
// wait_group<2>, so the copies for kt+2 and kt+3 stay in flight during the barrier and the MMAs.
// 16-M-tile raster groups; A loads at L2 evict_last, B loads and C stores at evict_first.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gemm_baseline {
constexpr int M = 16384, N = 16384, K = 16384;  // the only shape this kernel must handle
constexpr int BM = 128, BN = 256, BK = 32, THREADS = 256, STAGES = 4;
constexpr int A_STAGE_BYTES = BM * BK * 2;  // 8 KB, rows of 64 B
constexpr int B_STAGE_BYTES = BK * BN * 2;  // 16 KB, rows of 512 B
constexpr size_t SMEM_BYTES = size_t(STAGES) * (A_STAGE_BYTES + B_STAGE_BYTES);  // 96 KB
constexpr int MT = M / BM, NT = N / BN, GROUP = 16;
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "shape must be tile multiple");
static_assert(MT % GROUP == 0, "grouping needs MT multiple of GROUP");
}  // namespace gemm_baseline

__device__ __forceinline__ void cp_async16_hint(uint32_t s, const void* g, uint64_t pol) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(s), "l"(g), "l"(pol));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::); }
template <int NPEND>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(NPEND)); }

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
__device__ __forceinline__ void st_v2_hint(float* g, float a, float b, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;" ::"l"(g), "f"(a), "f"(b), "l"(pol) : "memory");
}

__global__ void __launch_bounds__(256, 1) gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                                     float* __restrict__ C) {
    using namespace gemm_baseline;
    extern __shared__ __align__(256) unsigned char smem_raw[];
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));

    // Grouped raster: 16 A row-tiles per group.
    const int bid = blockIdx.x;
    const int per_group = GROUP * NT;
    const int first_m = (bid / per_group) * GROUP;
    const int rem = bid % per_group;
    const int bm = (first_m + rem % GROUP) * BM;
    const int bn = (rem / GROUP) * BN;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;  // 2 x 4 warps, each 64 x 64

    uint64_t pol_a, pol_b;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_a));
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_b));

    auto load_stage = [&](int stage, int k0) {
        const uint32_t as = smem_base + stage * (A_STAGE_BYTES + B_STAGE_BYTES);
        const uint32_t bs = as + A_STAGE_BYTES;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {  // A: 128 rows x 4 chunks
            const int c = tid + i * THREADS;
            const int r = c >> 2, cc = c & 3;
            cp_async16_hint(as + r * 64 + ((cc ^ ((r >> 1) & 3)) << 4),
                            A + static_cast<size_t>(bm + r) * K + k0 + cc * 8, pol_a);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {  // B: 32 rows x 32 chunks
            const int c = tid + i * THREADS;
            const int r = c >> 5, cc = c & 31;
            cp_async16_hint(bs + r * 512 + ((cc ^ (r & 7)) << 4),
                            B + static_cast<size_t>(k0 + r) * N + bn + cc * 8, pol_b);
        }
    };

    float acc[4][8][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

    const int a_row = wm * 64 + (lane & 15);
    const int a_sw = ((lane & 15) >> 1) & 3;
    const int a_kc = lane >> 4;
    const int b_k = lane & 15;
    const int b_sw = lane & 7;
    const int b_nc = wn * 8 + (lane >> 4);

    // Fragment load for one k-substep (kk) of stage at smem addresses as/bs.
    auto load_frag = [&](uint32_t (&a)[4][4], uint32_t (&b)[8][2], uint32_t as, uint32_t bs, int kk) {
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
    };
    auto mma_frag = [&](const uint32_t (&a)[4][4], const uint32_t (&b)[8][2]) {
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) mma_16816(acc[mi][ni], a[mi], b[ni]);
    };

    constexpr int KT = K / BK;
    // Prologue: fill all STAGES stages (tiles 0..3), one commit group each.
    #pragma unroll
    for (int s = 0; s < STAGES; ++s) {
        load_stage(s, s * BK);
        cp_async_commit();
    }

    // Prologue: tile 0 ready, its kk=0 fragments loaded.
    uint32_t a0[4][4], b0[8][2];
    cp_async_wait<STAGES - 2>();
    __syncthreads();
    load_frag(a0, b0, smem_base, smem_base + A_STAGE_BYTES, 0);

    for (int kt = 0; kt < KT; ++kt) {
        const uint32_t as = smem_base + (kt % STAGES) * (A_STAGE_BYTES + B_STAGE_BYTES);
        const uint32_t bs = as + A_STAGE_BYTES;

        uint32_t a1[4][4], b1[8][2];
        load_frag(a1, b1, as, bs, 16);  // last smem read of stage kt before the barrier
        mma_frag(a0, b0);               // kk=0 MMAs of tile kt overlap the barrier wait

        // Groups committed so far: 0..kt+3, so wait<2> leaves tiles <= kt+1 landed.
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        if (kt + 1 < KT) {
            const uint32_t as1 = smem_base + ((kt + 1) % STAGES) * (A_STAGE_BYTES + B_STAGE_BYTES);
            load_frag(a0, b0, as1, as1 + A_STAGE_BYTES, 0);
        }
        // All warps have finished reading stage kt, so refill it with tile kt+4.
        const int pf = kt + STAGES;
        if (pf < KT) load_stage(kt % STAGES, pf * BK);
        cp_async_commit();

        mma_frag(a1, b1);  // kk=16 MMAs of tile kt
    }
    cp_async_wait<0>();

    uint64_t pol_c;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_c));
    const int gr = bm + wm * 64 + (lane >> 2);
    const int gc = bn + wn * 64 + (lane & 3) * 2;
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            float* p = C + static_cast<size_t>(gr + mi * 16) * N + gc + ni * 8;
            st_v2_hint(p, acc[mi][ni][0], acc[mi][ni][1], pol_c);
            st_v2_hint(p + static_cast<size_t>(8) * N, acc[mi][ni][2], acc[mi][ni][3], pol_c);
        }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_baseline;
    cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(SMEM_BYTES));
    const dim3 grid(MT * NT);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
