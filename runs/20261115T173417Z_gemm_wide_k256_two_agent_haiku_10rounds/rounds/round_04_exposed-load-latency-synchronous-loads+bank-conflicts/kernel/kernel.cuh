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
constexpr int NK = K / BK;                                  // 8 K-tiles per output tile
constexpr int TN = N / BN, TM = M / BM, NTILES = TM * TN;   // 65536 output tiles
constexpr int STAGES = 3;                                   // cp.async ring, 48 KB static smem
constexpr int GRID = 284;                                   // persistent: 2 blocks x 142 SMs
static_assert(M % BM == 0 && N % BN == 0 && K % BK == 0, "shape must tile exactly");
}  // namespace gemm_tuned

// Operand stages are XOR-swizzled (no padding) so ldmatrix and cp.async are bank-conflict-free:
//  A: 64-B rows, 16-B chunk c stored at c ^ ((row>>1)&3).
//  B: 256-B rows, 16-B chunk c stored at c ^ (row&7).
// The epilogue writes accumulators straight from registers (full 32-B sectors), so smem is only
// the operand ring, which lets the next tile's K-stages prefetch during the current tile's epilogue.
struct SmemIn {
    __half As[gemm_tuned::STAGES][gemm_tuned::BM][gemm_tuned::BK];
    __half Bs[gemm_tuned::STAGES][gemm_tuned::BK][gemm_tuned::BN];
};
__shared__ __align__(128) SmemIn sm;

__device__ __forceinline__ void cp_async16(void* smem_ptr, const void* gmem_ptr) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem_ptr));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int NW>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(NW)); }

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

// Asynchronously copy one K-tile (kt) of A (128x32) and B (32x128) for tile (bm,bn) into stage `buf`.
__device__ __forceinline__ void load_stage(int kt, int buf, const __half* __restrict__ A,
                                           const __half* __restrict__ B, int bm, int bn, int tid) {
    using namespace gemm_tuned;
    const int k0 = kt * BK;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int e = tid + q * THREADS;
        const int r = e >> 2, c = e & 3;
        cp_async16(&sm.As[buf][r][(c ^ ((r >> 1) & 3)) * 8],
                   A + static_cast<std::size_t>(bm + r) * K + k0 + c * 8);
    }
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int e = tid + q * THREADS;
        const int r = e >> 4, c = e & 15;
        cp_async16(&sm.Bs[buf][r][(c ^ (r & 7)) * 8],
                   B + static_cast<std::size_t>(k0 + r) * N + bn + c * 8);
    }
}

// Persistent GEMM: each block walks output tiles t = blockIdx.x + i*gridDim.x.
// The K-step stream (tile, kt) is pipelined across tile boundaries with a 3-stage cp.async ring
// (prefetch distance 2, wait_group<1>), so the next tile's loads hide behind the current epilogue.
__global__ void __launch_bounds__(gemm_tuned::THREADS, 2) gemm_kernel(const __half* __restrict__ A,
                                                                       const __half* __restrict__ B,
                                                                       float* __restrict__ C) {
    using namespace gemm_tuned;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;  // 2 x 4 warp grid, warp tile 64x32

    const int ntile = (NTILES - blockIdx.x + gridDim.x - 1) / gridDim.x;
    const int total = ntile * NK;

    // Prologue: prefetch steps 0 .. STAGES-2.
#pragma unroll
    for (int p = 0; p < STAGES - 1; ++p) {
        if (p < total) {
            const int t = blockIdx.x + (p / NK) * gridDim.x;
            load_stage(p % NK, p % STAGES, A, B, (t / TN) * BM, (t % TN) * BN, tid);
        }
        cp_async_commit();
    }

    const uint32_t as_base = smem_u32(&sm.As[0][0][0]);
    const uint32_t bs_base = smem_u32(&sm.Bs[0][0][0]);
    const int a_r = wm * 64 + (lane & 15);
    const int a_sw = (lane >> 1) & 3;
    const int a_kc = lane >> 4;
    const int b_k = lane & 15;
    const int b_c = wn * 4 + (lane >> 4);
    const int b_sw = lane & 7;

    float acc[4][4][4];  // [m16 tile][n8 tile][4]

    for (int s = 0; s < total; ++s) {
        const int kt = s % NK;
        const int buf = s % STAGES;

        cp_async_wait<STAGES - 2>();  // step s has landed
        __syncthreads();              // also: all warps finished computing step s-1

        const int sn = s + STAGES - 1;
        if (sn < total) {
            const int t = blockIdx.x + (sn / NK) * gridDim.x;
            load_stage(sn % NK, sn % STAGES, A, B, (t / TN) * BM, (t % TN) * BN, tid);
        }
        cp_async_commit();

        if (kt == 0) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;
        }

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

        if (kt == NK - 1) {
            // Epilogue straight from registers: each quad writes 32 contiguous bytes per row (full sectors).
            const int t = blockIdx.x + (s / NK) * gridDim.x;
            const int bm = (t / TN) * BM, bn = (t % TN) * BN;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int row = bm + wm * 64 + i * 16 + (lane >> 2);
                    const int col = bn + wn * 32 + j * 8 + (lane & 3) * 2;
                    float* p0 = C + static_cast<std::size_t>(row) * N + col;
                    float* p1 = C + static_cast<std::size_t>(row + 8) * N + col;
                    __stcs(reinterpret_cast<float2*>(p0), make_float2(acc[i][j][0], acc[i][j][1]));
                    __stcs(reinterpret_cast<float2*>(p1), make_float2(acc[i][j][2], acc[i][j][3]));
                }
            }
        }
    }
    cp_async_wait<0>();
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_tuned;
    gemm_kernel<<<GRID, THREADS, 0, stream>>>(A, B, C);
}
