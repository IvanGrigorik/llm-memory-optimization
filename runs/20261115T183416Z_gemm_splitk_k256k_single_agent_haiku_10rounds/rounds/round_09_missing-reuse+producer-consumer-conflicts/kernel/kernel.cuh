// FP16 x FP16 -> FP32 split-K GEMM on tensor cores (mma.sync m16n8k16).
// 128x256 block tile, 8 warps each owning a 64x64 sub-tile, BK=64 with a 2-stage cp.async
// pipeline in dynamic smem (96 KB, one block per SM). XOR-swizzled smem, ldmatrix fragments.
// K split 13 ways (balanced; 416 blocks ~ 2.9 waves). Partial stores use streaming (.cs)
// hints so they do not evict the A/B operands from L2. Last-arriving block per tile reduces.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gemm_baseline {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 128, BN = 256, BK = 64, THREADS = 256, STAGES = 2;
constexpr int SPLIT = 13;
constexpr int TOTAL_KT = K / BK;             // 4096 k-tiles of 64
constexpr int TILES_M = M / BM, TILES_N = N / BN;
constexpr int NTILES = TILES_M * TILES_N;    // 32
constexpr size_t SMEM_BYTES = size_t(STAGES) * (BM * BK + BK * BN) * sizeof(__half);  // 98304
static_assert(K % BK == 0, "tiling");
}  // namespace gemm_baseline

// Partial sums: one 1024x1024 fp32 plane per K split (static device buffer).
__device__ float g_partial[gemm_baseline::SPLIT][gemm_baseline::M * gemm_baseline::N];
// Per-tile arrival counters; the last arriving block reduces and resets its counter.
__device__ unsigned int g_tile_count[gemm_baseline::NTILES];

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int n>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(n)); }

__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void mma_16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Streaming 64-bit store (evict-first in L2).
__device__ __forceinline__ void st_cs_v2(float* p, float a, float b) {
    asm volatile("st.global.cs.v2.f32 [%0], {%1, %2};\n" ::"l"(p), "f"(a), "f"(b) : "memory");
}

__global__ void __launch_bounds__(gemm_baseline::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gemm_baseline;
    extern __shared__ __align__(128) unsigned char g_smem[];
    __half* sA = reinterpret_cast<__half*>(g_smem);     // [STAGES][BM*BK]
    __half* sB = sA + STAGES * BM * BK;                 // [STAGES][BK*BN]

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;            // 2 x 4 warps, warp tile 64x64
    const int split = blockIdx.x / NTILES, tile = blockIdx.x % NTILES;
    const int m0 = (tile / TILES_N) * BM, n0 = (tile % TILES_N) * BN;
    const int kt_lo = (split * TOTAL_KT) / SPLIT;
    const int kt_hi = ((split + 1) * TOTAL_KT) / SPLIT;
    const int niters = kt_hi - kt_lo;

    auto load_tile = [&](int stage, int j) {
        const int k0 = (kt_lo + j) * BK;
        __half* a_dst = sA + stage * BM * BK;
        __half* b_dst = sB + stage * BK * BN;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * THREADS;      // 0..1023 : 128 rows x 8 chunks
            const int row = idx >> 3, c = idx & 7;
            const __half* src = A + static_cast<size_t>(m0 + row) * K + k0 + c * 8;
            cp_async16(smem_u32(&a_dst[row * BK + ((c ^ (row & 7)) * 8)]), src);
        }
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * THREADS;      // 0..2047 : 64 rows x 32 chunks
            const int row = idx >> 5, c = idx & 31;
            const __half* src = B + static_cast<size_t>(k0 + row) * N + n0 + c * 8;
            cp_async16(smem_u32(&b_dst[row * BN + ((c ^ (row & 7)) * 8)]), src);
        }
    };

    float acc[4][8][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < niters) load_tile(s, s);
        cp_commit();
    }

    for (int j = 0; j < niters; ++j) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        {
            const int nj_ = j + STAGES - 1;
            if (nj_ < niters) load_tile(nj_ % STAGES, nj_);
            cp_commit();
        }
        const __half* a_s = sA + (j % STAGES) * BM * BK;
        const __half* b_s = sB + (j % STAGES) * BK * BN;
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {
            uint32_t af[4][4];
            uint32_t bf[8][2];
#pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int row = wm * 64 + mi * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int chunk = kk * 2 + (lane >> 4);
                ldsm_x4(af[mi], smem_u32(&a_s[row * BK + ((chunk ^ (row & 7)) * 8)]));
            }
#pragma unroll
            for (int nb = 0; nb < 4; ++nb) {
                const int krow = kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int nchunk = (wn * 64 + nb * 16) / 8 + (lane >> 4);
                uint32_t r[4];
                ldsm_x4_t(r, smem_u32(&b_s[krow * BN + ((nchunk ^ (krow & 7)) * 8)]));
                bf[nb * 2][0] = r[0];
                bf[nb * 2][1] = r[1];
                bf[nb * 2 + 1][0] = r[2];
                bf[nb * 2 + 1][1] = r[3];
            }
#pragma unroll
            for (int mi = 0; mi < 4; ++mi)
#pragma unroll
                for (int ni = 0; ni < 8; ++ni) mma_16816(acc[mi][ni], af[mi], bf[ni][0], bf[ni][1]);
        }
    }

    // Write this split's partial tile with streaming stores.
    const int gid = lane >> 2, tig = lane & 3;
    float* P = g_partial[split];
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int row = m0 + wm * 64 + mi * 16 + gid;
            const int col = n0 + wn * 64 + ni * 8 + tig * 2;
            st_cs_v2(&P[row * N + col], acc[mi][ni][0], acc[mi][ni][1]);
            st_cs_v2(&P[(row + 8) * N + col], acc[mi][ni][2], acc[mi][ni][3]);
        }

    // The last arriving block for this tile reduces the SPLIT partials into C.
    __threadfence();
    __syncthreads();
    int* flag = reinterpret_cast<int*>(sA);            // reuse smem (main loop finished)
    if (tid == 0) *flag = (atomicAdd(&g_tile_count[tile], 1u) == static_cast<unsigned>(SPLIT - 1));
    __syncthreads();
    if (*flag == 0) return;
    __threadfence();

    constexpr int TILE_V4 = BM * BN / 4;
    for (int idx = tid; idx < TILE_V4; idx += THREADS) {
        const int r = idx / (BN / 4), c4 = idx % (BN / 4);
        const size_t off = static_cast<size_t>(m0 + r) * N + n0 + c4 * 4;
        float4 s = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
        for (int sp = 0; sp < SPLIT; ++sp) {
            const float4 v = __ldcg(reinterpret_cast<const float4*>(&g_partial[sp][off]));
            s.x += v.x; s.y += v.y; s.z += v.z; s.w += v.w;
        }
        *reinterpret_cast<float4*>(&C[off]) = s;
    }
    if (tid == 0) g_tile_count[tile] = 0;              // reset for the next launch
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_baseline;
    cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_BYTES);
    gemm_kernel<<<SPLIT * NTILES, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
