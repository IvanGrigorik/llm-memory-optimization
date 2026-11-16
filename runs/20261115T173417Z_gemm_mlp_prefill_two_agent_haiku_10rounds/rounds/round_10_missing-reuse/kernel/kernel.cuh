#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gemm_baseline {
constexpr int M = 8192, N = 28672, K = 8192;
constexpr int BM = 128, BN = 256, BK = 32, THREADS = 256, STAGES = 4;
constexpr int A_STAGE_BYTES = BM * BK * 2;               // 8 KB
constexpr int B_STAGE_BYTES = BK * BN * 2;               // 16 KB
constexpr int STAGE_BYTES = A_STAGE_BYTES + B_STAGE_BYTES;
constexpr int SMEM_BYTES = STAGES * STAGE_BYTES + 128;  // +128 for manual alignment
constexpr int GROUP_M = 32;                             // wider M group: B panel reused by 32 blocks in L2
constexpr int M_TILES = M / BM, N_TILES = N / BN;
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "shape must be tile multiple");
static_assert(M_TILES % GROUP_M == 0, "group must divide M tiles");
}  // namespace gemm_baseline

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N_PENDING>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N_PENDING)); }

__device__ __forceinline__ void ldmatrix_x4(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void mma_16816(float* d, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// C[M,N] = A[M,K] * B[K,N], row-major, FP16 inputs, FP32 accumulate.
// 128x256x32 block tile, 8 warps (2x4) each owning 64x64, mma.sync m16n8k16,
// 4-stage cp.async pipeline, ldmatrix with XOR-swizzled smem, 16-byte global loads.
// One block per SM; group-M (32) rasterization so each B panel read from DRAM
// is shared by 32 concurrent blocks (halves B re-reads vs. group 16).
// C is written with streaming (evict-first) stores so it does not evict A/B panels.
// Producer side: global source pointers and smem destination offsets are computed
// once per thread and advanced per k-tile, so each pipeline issue is cheap.
__global__ void __launch_bounds__(256, 1) gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                                     float* __restrict__ C) {
    using namespace gemm_baseline;
    extern __shared__ unsigned char smem_raw[];
    const uint32_t smem = (__cvta_generic_to_shared(smem_raw) + 127u) & ~127u;

    const int b = blockIdx.x;
    const int grp = b / (GROUP_M * N_TILES);
    const int m_tile = grp * GROUP_M + (b % GROUP_M);
    const int n_tile = (b % (GROUP_M * N_TILES)) / GROUP_M;
    const int bm = m_tile * BM, bn = n_tile * BN;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;

    // Producer addressing: per-thread source pointers (advance by BK in K) and smem offsets.
    const __half* a_src[2];
    uint32_t a_off[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int id = tid + i * THREADS;
        const int r = id >> 2, c = id & 3;
        a_src[i] = A + static_cast<std::size_t>(bm + r) * K + c * 8;
        a_off[i] = r * 64 + ((c ^ ((r >> 1) & 3)) << 4);
    }
    const __half* b_src[4];
    uint32_t b_off[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int id = tid + i * THREADS;
        const int r = id >> 5, c = id & 31;
        b_src[i] = B + static_cast<std::size_t>(r) * N + bn + c * 8;
        b_off[i] = r * 512 + ((c ^ (r & 7)) << 4);
    }

    auto load_stage = [&](int slot, int kt) {
        const uint32_t sA = smem + slot * STAGE_BYTES;
        const uint32_t sB = sA + A_STAGE_BYTES;
        const int k0 = kt * BK;
#pragma unroll
        for (int i = 0; i < 2; ++i) cp_async16(sA + a_off[i], a_src[i] + k0);
#pragma unroll
        for (int i = 0; i < 4; ++i) cp_async16(sB + b_off[i], b_src[i] + static_cast<std::size_t>(k0) * N);
    };

    float acc[4][8][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int t = 0; t < 4; ++t) acc[i][j][t] = 0.0f;

    constexpr int KT = K / BK;
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        load_stage(s, s);
        cp_async_commit();
    }

    for (int kt = 0; kt < KT; ++kt) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        const int nk = kt + STAGES - 1;
        if (nk < KT) load_stage(nk % STAGES, nk);
        cp_async_commit();

        const uint32_t sA = smem + (kt % STAGES) * STAGE_BYTES;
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
                for (int ni = 0; ni < 8; ++ni) mma_16816(acc[mi][ni], a[mi], bf[ni]);
        }
    }
    cp_async_wait<0>();

    const int rbase = bm + wm * 64 + (lane >> 2);
    const int cbase = bn + wn * 64 + (lane & 3) * 2;
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int r = rbase + mi * 16, c = cbase + ni * 8;
            __stcs(reinterpret_cast<float2*>(C + static_cast<std::size_t>(r) * N + c),
                   make_float2(acc[mi][ni][0], acc[mi][ni][1]));
            __stcs(reinterpret_cast<float2*>(C + static_cast<std::size_t>(r + 8) * N + c),
                   make_float2(acc[mi][ni][2], acc[mi][ni][3]));
        }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_baseline;
    cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    const dim3 grid(M_TILES * N_TILES);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
