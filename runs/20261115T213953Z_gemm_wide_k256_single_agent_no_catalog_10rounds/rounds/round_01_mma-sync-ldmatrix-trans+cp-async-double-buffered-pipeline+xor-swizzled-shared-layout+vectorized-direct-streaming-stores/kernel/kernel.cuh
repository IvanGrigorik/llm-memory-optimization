// FP16xFP16->FP32 GEMM, fixed shape 32768x32768x256. Only this file is editable.
// mma.sync.m16n8k16 + ldmatrix (plain for A, .trans for B), XOR-swizzled shared tiles,
// cp.async double buffering, direct vectorized streaming stores from the accumulators.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gemm_opt {
constexpr int M = 32768, N = 32768, K = 256;
constexpr int BM = 128, BN = 64, BK = 64;      // block tile / K chunk
constexpr int THREADS = 256;
constexpr int WM = 4, WN = 2;                  // warp grid
constexpr int WARP_M = BM / WM;                // 32
constexpr int WARP_N = BN / WN;                // 32
constexpr int STAGES = 2;
constexpr int KB = K / BK;                     // 4 k-chunks
constexpr int A_TILE = BM * BK;                // halves per A stage (8192)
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

// Global -> shared with 16B cp.async; rows are 64 halves (8 chunks of 16B), chunk XOR-swizzled by row.
__device__ __forceinline__ void load_stage(const __half* __restrict__ A, const __half* __restrict__ B,
                                           __half* __restrict__ sA, __half* __restrict__ sB,
                                           int bm, int bn, int k0, int stage, int tid) {
    using namespace gemm_opt;
    __half* dA = sA + stage * A_TILE;
    __half* dB = sB + stage * B_TILE;
#pragma unroll
    for (int i = 0; i < (A_TILE / 8) / THREADS; ++i) {   // 4 iters
        int idx = tid + i * THREADS;
        int r = idx >> 3, c = idx & 7;
        cp_async16(smem_u32(dA + r * BK + ((c ^ (r & 7)) << 3)),
                   A + (std::size_t)(bm + r) * K + k0 + (c << 3));
    }
#pragma unroll
    for (int i = 0; i < (B_TILE / 8) / THREADS; ++i) {   // 2 iters
        int idx = tid + i * THREADS;
        int r = idx >> 3, c = idx & 7;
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

    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[i][j][k] = 0.f;

    const int mi = (lane >> 3) & 3;   // which of the 4 8x8 tiles
    const int rr = lane & 7;          // row inside the tile

    // prologue: 2 stages in flight
    load_stage(A, B, sA, sB, bm, bn, 0 * BK, 0, tid);
    cp_commit();
    load_stage(A, B, sA, sB, bm, bn, 1 * BK, 1, tid);
    cp_commit();

#pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
        const int st = kb & (STAGES - 1);
        cp_wait<1>();
        __syncthreads();

        const __half* dA = sA + st * A_TILE;
        const __half* dB = sB + st * B_TILE;
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            uint32_t a[2][4], b[4][2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                int chunk = (kk >> 3) + (mi >> 1);
                int row = wm * WARP_M + mt * 16 + (mi & 1) * 8 + rr;
                ldmatrix_x4(a[mt], smem_u32(dA + row * BK + ((chunk ^ (row & 7)) << 3)));
            }
#pragma unroll
            for (int jp = 0; jp < 2; ++jp) {
                int chunk = wn * 4 + jp * 2 + (mi >> 1);
                int row = kk + (mi & 1) * 8 + rr;
                uint32_t d[4];
                ldmatrix_x4_trans(d, smem_u32(dB + row * BN + ((chunk ^ (row & 7)) << 3)));
                b[jp * 2 + 0][0] = d[0];
                b[jp * 2 + 0][1] = d[1];
                b[jp * 2 + 1][0] = d[2];
                b[jp * 2 + 1][1] = d[3];
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) mma16816(acc[mt][nt], a[mt], b[nt]);
        }

        __syncthreads();
        if (kb + STAGES < KB) load_stage(A, B, sA, sB, bm, bn, (kb + STAGES) * BK, (kb + STAGES) & (STAGES - 1), tid);
        cp_commit();   // keep group counts uniform (may be empty)
    }

    // Epilogue: float2 streaming stores straight from the accumulators.
    const int r0 = bm + wm * WARP_M + (lane >> 2);
    const int c0 = bn + wn * WARP_N + ((lane & 3) << 1);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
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
