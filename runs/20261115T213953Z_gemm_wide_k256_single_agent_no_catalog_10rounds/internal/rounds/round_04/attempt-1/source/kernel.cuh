// FP16xFP16->FP32 GEMM, fixed shape 32768x32768x256. Only this file is editable.
// mma.sync.m16n8k16 + ldmatrix (plain A, .trans B), XOR-swizzled shared tiles.
// 128x128 tile over 8 warps of 64x32 (fewest shared-load instructions per output),
// 3-stage cp.async prefetching STAGES-1 ahead so only ONE __syncthreads per K chunk.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gemm_opt {
constexpr int M = 32768, N = 32768, K = 256;
constexpr int BM = 128, BN = 128, BK = 32;     // square block tile / K chunk
constexpr int THREADS = 256;
constexpr int WM = 2, WN = 4;                  // warp grid
constexpr int WARP_M = BM / WM;                // 64
constexpr int WARP_N = BN / WN;                // 32
constexpr int MT = WARP_M / 16;                // 4 m-tiles per warp
constexpr int NT = WARP_N / 8;                 // 4 n-tiles per warp
constexpr int STAGES = 3;
constexpr int KB = K / BK;                     // 8 k-chunks
constexpr int A_TILE = BM * BK;                // halves per A stage (4096)
constexpr int B_TILE = BK * BN;                // halves per B stage (4096)
constexpr int SMEM_BYTES = STAGES * (A_TILE + B_TILE) * 2;  // 49152
}  // namespace gemm_opt

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N_>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N_));
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&d)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&d)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(addr));
}
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// A rows are BK=32 halves (4 x 16B chunks), B rows are BN=128 halves (16 x 16B chunks).
__device__ __forceinline__ void load_stage(const __half* __restrict__ A, const __half* __restrict__ B,
                                           __half* __restrict__ sA, __half* __restrict__ sB,
                                           int bm, int bn, int k0, int stage, int tid) {
    using namespace gemm_opt;
    __half* dA = sA + stage * A_TILE;
    __half* dB = sB + stage * B_TILE;
#pragma unroll
    for (int i = 0; i < (A_TILE / 8) / THREADS; ++i) {   // 2 iters
        int idx = tid + i * THREADS;
        int r = idx >> 2, c = idx & 3;
        cp_async16(smem_u32(dA + r * BK + ((c ^ (r & 3)) << 3)),
                   A + (std::size_t)(bm + r) * K + k0 + (c << 3));
    }
#pragma unroll
    for (int i = 0; i < (B_TILE / 8) / THREADS; ++i) {   // 2 iters
        int idx = tid + i * THREADS;
        int r = idx >> 4, c = idx & 15;
        cp_async16(smem_u32(dB + r * BN + ((c ^ (r & 7)) << 3)),
                   B + (std::size_t)(k0 + r) * N + bn + (c << 3));
    }
}

__global__ void __launch_bounds__(gemm_opt::THREADS, 2) gemm_kernel(const __half* __restrict__ A,
                                                                   const __half* __restrict__ B,
                                                                   float* __restrict__ C) {
    using namespace gemm_opt;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* sA = reinterpret_cast<__half*>(smem_raw);
    __half* sB = sA + STAGES * A_TILE;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[i][j][k] = 0.f;

    const int mi = (lane >> 3) & 3;   // which of the 4 8x8 tiles
    const int rr = lane & 7;          // row inside the tile

    // prologue: prefetch STAGES-1 chunks ahead
    load_stage(A, B, sA, sB, bm, bn, 0 * BK, 0, tid);
    cp_commit();
    load_stage(A, B, sA, sB, bm, bn, 1 * BK, 1, tid);
    cp_commit();

    int rd = 0;              // stage to consume
    int wr = STAGES - 1;     // stage to refill
#pragma unroll 1
    for (int kb = 0; kb < KB; ++kb) {
        cp_wait<STAGES - 2>();
        __syncthreads();     // also guarantees the refilled stage is no longer read
        if (kb + STAGES - 1 < KB) load_stage(A, B, sA, sB, bm, bn, (kb + STAGES - 1) * BK, wr, tid);
        cp_commit();         // keep group counts uniform (may be empty)

        const __half* dA = sA + rd * A_TILE;
        const __half* dB = sB + rd * B_TILE;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t a[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                int chunk = (kk >> 3) + (mi >> 1);
                int row = wm * WARP_M + mt * 16 + (mi & 1) * 8 + rr;
                ldmatrix_x4(a[mt], smem_u32(dA + row * BK + ((chunk ^ (row & 3)) << 3)));
            }
#pragma unroll
            for (int jp = 0; jp < NT / 2; ++jp) {
                int chunk = wn * (WARP_N / 8) + jp * 2 + (mi >> 1);
                int row = kk + (mi & 1) * 8 + rr;
                uint32_t d[4];
                ldmatrix_x4_trans(d, smem_u32(dB + row * BN + ((chunk ^ (row & 7)) << 3)));
                const uint32_t b0[2] = {d[0], d[1]};
                const uint32_t b1[2] = {d[2], d[3]};
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    mma16816(acc[mt][jp * 2 + 0], a[mt], b0);
                    mma16816(acc[mt][jp * 2 + 1], a[mt], b1);
                }
            }
        }
        rd = (rd + 1 == STAGES) ? 0 : rd + 1;
        wr = (wr + 1 == STAGES) ? 0 : wr + 1;
    }

    // Epilogue: float2 streaming stores straight from the accumulators.
    const int r0 = bm + wm * WARP_M + (lane >> 2);
    const int c0 = bn + wn * WARP_N + ((lane & 3) << 1);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            float* p0 = C + (std::size_t)(r0 + mt * 16) * N + c0 + nt * 8;
            __stcs(reinterpret_cast<float2*>(p0), make_float2(acc[mt][nt][0], acc[mt][nt][1]));
            float* p1 = p0 + 8 * (std::size_t)N;
            __stcs(reinterpret_cast<float2*>(p1), make_float2(acc[mt][nt][2], acc[mt][nt][3]));
        }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_opt;
    static bool inited = false;
    if (!inited) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        inited = true;
    }
    const dim3 grid(N / BN, M / BM);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
