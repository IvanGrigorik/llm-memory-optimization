// FP16 x FP16 -> FP32 GEMM on tensor cores (mma.sync + ldmatrix) for M=N=32768, K=256.
// Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gemm_tuned {
constexpr int M = 32768, N = 32768, K = 256;
constexpr int BM = 128, BN = 128, BK = 32, THREADS = 256;  // 8 warps, each 64x32 of C
constexpr int NK = K / BK;                                  // 8 K-tiles
constexpr int CSTR = 40;                                    // fp32 epilogue row stride (words), 8 mod 32
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "shape must tile exactly");
}  // namespace gemm_tuned

// Operand stages are XOR-swizzled so ldmatrix and 16-B shared stores are conflict-free:
//  A: 64-B rows, 16-B chunk c stored at c ^ ((row>>1)&3).
//  B: 256-B rows, 16-B chunk c stored at c ^ (row&7).
// The stages are reused as the fp32 epilogue staging buffer after the main loop.
union SmemT {
    struct {
        __half As[2][gemm_tuned::BM][gemm_tuned::BK];
        __half Bs[2][gemm_tuned::BK][gemm_tuned::BN];
    } in;
    float Cw[8][16][gemm_tuned::CSTR];
};
__shared__ __align__(128) SmemT sm;

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t addr, uint32_t (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t addr, uint32_t (&r)[4]) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void mma_16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Register-staged prefetch: each thread holds its 4 uint4 chunks (2 of A, 2 of B) of the K-tile in
// flight. The global loads for tile kt+2 are issued during compute of kt, and the registers are
// written to the free stage at the top of kt+1. Every load gets one full compute window to land.
__device__ __forceinline__ void gather_tile(int kt, const __half* __restrict__ A, const __half* __restrict__ B,
                                            int bm, int bn, int tid, uint4 (&pa)[2], uint4 (&pb)[2]) {
    using namespace gemm_tuned;
    const int k0 = kt * BK;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int e = tid + q * THREADS;
        const int r = e >> 2, c = e & 3;
        pa[q] = *reinterpret_cast<const uint4*>(A + static_cast<std::size_t>(bm + r) * K + k0 + c * 8);
    }
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int e = tid + q * THREADS;
        const int r = e >> 4, c = e & 15;
        pb[q] = *reinterpret_cast<const uint4*>(B + static_cast<std::size_t>(k0 + r) * N + bn + c * 8);
    }
}

__device__ __forceinline__ void store_tile(int buf, const uint4 (&pa)[2], const uint4 (&pb)[2], int tid) {
    using namespace gemm_tuned;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int e = tid + q * THREADS;
        const int r = e >> 2, c = e & 3;
        *reinterpret_cast<uint4*>(&sm.in.As[buf][r][(c ^ ((r >> 1) & 3)) * 8]) = pa[q];
    }
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int e = tid + q * THREADS;
        const int r = e >> 4, c = e & 15;
        *reinterpret_cast<uint4*>(&sm.in.Bs[buf][r][(c ^ (r & 7)) * 8]) = pb[q];
    }
}

// C[M,N] = A[M,K] * B[K,N], row-major. Each block computes a 128x128 tile of C.
// mma.sync m16n8k16 with ldmatrix from XOR-swizzled shared memory, a 2-stage smem ring fed by
// register-staged global prefetch (distance 2, no cold start per K-step), and a conflict-free
// shared-memory epilogue with float4 full-row stores.
__global__ void __launch_bounds__(gemm_tuned::THREADS, 2) gemm_kernel(const __half* __restrict__ A,
                                                                       const __half* __restrict__ B,
                                                                       float* __restrict__ C) {
    using namespace gemm_tuned;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;  // 2 x 4 warp grid, warp tile 64x32
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;

    float acc[4][4][4];  // [m16 tile][n8 tile][4]
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int t = 0; t < 4; ++t) acc[i][j][t] = 0.0f;

    uint4 pa[2], pb[2];
    // Prologue: tile 0 into stage 0, tile 1 held in registers.
    gather_tile(0, A, B, bm, bn, tid, pa, pb);
    store_tile(0, pa, pb, tid);
    gather_tile(1, A, B, bm, bn, tid, pa, pb);

    const uint32_t as_base = smem_u32(&sm.in.As[0][0][0]);
    const uint32_t bs_base = smem_u32(&sm.in.Bs[0][0][0]);
    const int a_r = wm * 64 + (lane & 15);
    const int a_sw = (lane >> 1) & 3;
    const int a_kc = lane >> 4;
    const int b_k = lane & 15;
    const int b_c = wn * 4 + (lane >> 4);
    const int b_sw = lane & 7;

    for (int kt = 0; kt < NK; ++kt) {
        __syncthreads();  // tile kt visible in stage kt&1; all warps finished compute kt-1
        if (kt + 1 < NK) {
            store_tile((kt + 1) & 1, pa, pb, tid);  // pa/pb hold tile kt+1
            if (kt + 2 < NK) gather_tile(kt + 2, A, B, bm, bn, tid, pa, pb);
        }

        const int buf = kt & 1;
        const uint32_t a_stage = as_base + buf * (BM * BK * 2);
        const uint32_t b_stage = bs_base + buf * (BK * BN * 2);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t a[4][4];
            uint32_t b[2][4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int row = a_r + i * 16;
                const int phys = (2 * kk + a_kc) ^ a_sw;
                ldmatrix_x4(a_stage + row * (BK * 2) + phys * 16, a[i]);
            }
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int k = kk * 16 + b_k;
                const int phys = (b_c + 2 * p) ^ b_sw;
                ldmatrix_x4_trans(b_stage + k * (BN * 2) + phys * 16, b[p]);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    mma_16816(acc[i][j], a[i], b[j >> 1][(j & 1) * 2], b[j >> 1][(j & 1) * 2 + 1]);
        }
    }
    __syncthreads();  // all operand reads done; smem can be reused for the epilogue

#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = lane >> 2, c = j * 8 + (lane & 3) * 2;
            *reinterpret_cast<float2*>(&sm.Cw[warp][r][c]) = make_float2(acc[i][j][0], acc[i][j][1]);
            *reinterpret_cast<float2*>(&sm.Cw[warp][r + 8][c]) = make_float2(acc[i][j][2], acc[i][j][3]);
        }
        __syncwarp();
        // 16 rows x 32 floats = 128 float4; each lane stores 4 of them, rows fully coalesced.
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const int e = lane + 32 * t;
            const int r = e >> 3, cv = e & 7;
            const float4 v = *reinterpret_cast<const float4*>(&sm.Cw[warp][r][cv * 4]);
            const int row = bm + wm * 64 + i * 16 + r;
            const int col = bn + wn * 32 + cv * 4;
            *reinterpret_cast<float4*>(C + static_cast<std::size_t>(row) * N + col) = v;
        }
        __syncwarp();
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_tuned;
    const dim3 grid(N / BN, M / BM);
    gemm_kernel<<<grid, THREADS, 0, stream>>>(A, B, C);
}
