// FP16 x FP16 -> FP32 GEMM: mma.sync m16n8k16 + ldmatrix on a 128x256x32 block tile.
// 8 warps (64x64 each), 4-stage cp.async ring, XOR-swizzled smem for conflict-free ldmatrix.
// Producer-consumer: block-wide __syncthreads removed from the k-loop. Full/empty mbarriers per stage:
// cp.async completion arrives on full[s]; each thread arrives on empty[s] after reading the stage.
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
constexpr size_t RING_BYTES = size_t(STAGES) * (A_STAGE_BYTES + B_STAGE_BYTES);  // 96 KB
constexpr size_t SMEM_BYTES = RING_BYTES + 64;  // + 8 mbarriers (full[4], empty[4])
constexpr int MT = M / BM, NT = N / BN, GROUP = 16;
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "shape must be tile multiple");
static_assert(MT % GROUP == 0, "grouping needs MT multiple of GROUP");
}  // namespace gemm_baseline

__device__ __forceinline__ void cp_async16_hint(uint32_t s, const void* g, uint64_t pol) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(s), "l"(g), "l"(pol));
}
__device__ __forceinline__ void cp_async_mbar_arrive(uint32_t bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t bar, uint32_t cnt) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(bar), "r"(cnt) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(bar) : "memory");
}
// sm_89 has no try_wait (sm_90+); spin on test_wait.parity instead.
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    asm volatile("{\n\t.reg .pred P1;\n\tLAB_WAIT:\n\t"
                 "mbarrier.test_wait.parity.shared.b64 P1, [%0], %1;\n\t"
                 "@P1 bra DONE;\n\tbra LAB_WAIT;\n\tDONE:\n\t}" ::"r"(bar), "r"(parity) : "memory");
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
__device__ __forceinline__ void st_v2_hint(float* g, float a, float b, uint64_t pol) {
    asm volatile("st.global.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;" ::"l"(g), "f"(a), "f"(b), "l"(pol) : "memory");
}

__global__ void __launch_bounds__(256, 1) gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                                     float* __restrict__ C) {
    using namespace gemm_baseline;
    extern __shared__ __align__(256) unsigned char smem_raw[];
    const uint32_t smem_base = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    const uint32_t bar_base = smem_base + static_cast<uint32_t>(RING_BYTES);  // full[s] at +8s, empty[s] at +32+8s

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

    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbar_init(bar_base + 8 * s, THREADS);       // full: every thread's cp.async arrives
            mbar_init(bar_base + 32 + 8 * s, THREADS);  // empty: every thread's reads arrive
        }
    }
    __syncthreads();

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
    // Prologue: tiles 0..STAGES-2 in flight; tile 0 ready, its kk=0 fragments loaded.
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        load_stage(s, s * BK);
        cp_async_mbar_arrive(bar_base + 8 * s);
    }
    uint32_t a0[4][4], b0[8][2];
    mbar_wait(bar_base, 0);
    load_frag(a0, b0, smem_base, smem_base + A_STAGE_BYTES, 0);

    for (int kt = 0; kt < KT; ++kt) {
        const int s = kt % STAGES;
        const uint32_t as = smem_base + s * (A_STAGE_BYTES + B_STAGE_BYTES);
        const uint32_t bs = as + A_STAGE_BYTES;

        uint32_t a1[4][4], b1[8][2];
        load_frag(a1, b1, as, bs, 16);
        mma_frag(a0, b0);  // kk=0 MMAs of tile kt

        if (kt + 1 < KT) {  // tile kt+1 landed (all threads' copies), load its kk=0 fragments
            const int s1 = (kt + 1) % STAGES;
            mbar_wait(bar_base + 8 * s1, ((kt + 1) / STAGES) & 1);
            const uint32_t as1 = smem_base + s1 * (A_STAGE_BYTES + B_STAGE_BYTES);
            load_frag(a0, b0, as1, as1 + A_STAGE_BYTES, 0);
        }
        // Refill stage of tile kt-1: wait until all threads finished reading it.
        const int pf = kt + STAGES - 1;
        if (pf < KT) {
            const int ps = pf % STAGES;
            if (pf >= STAGES) mbar_wait(bar_base + 32 + 8 * ps, ((pf / STAGES) - 1) & 1);
            load_stage(ps, pf * BK);
            cp_async_mbar_arrive(bar_base + 8 * ps);
        }

        mma_frag(a1, b1);  // kk=16 MMAs of tile kt
        mbar_arrive(bar_base + 32 + 8 * s);  // this thread is done reading stage s
    }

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
