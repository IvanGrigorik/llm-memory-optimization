
// FP16xFP16 -> FP32 GEMM for the single shape M=N=1024, K=262144 on sm_89.
// 128x128x32 block tile, 8 warps in a 2x4 grid (warp tile 64x32),
// mma.m16n8k16 + ldmatrix, 5-stage cp.async pipeline, split-K=2 with FP32 atomics.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gk {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 128, BN = 128, BK = 32;
constexpr int THREADS = 256;
constexpr int STAGES = 5;
constexpr int SPLIT = 2;
constexpr int KCHUNK = K / SPLIT;

constexpr int AS_LD = BK + 8;   // 40 halves per row (padded -> conflict free ldmatrix)
constexpr int BS_LD = BN + 8;   // 136 halves per row
constexpr int AS_ELEMS = BM * AS_LD;
constexpr int BS_ELEMS = BK * BS_LD;
constexpr int CS_LD = BN + 4;
constexpr int PIPE_BYTES = STAGES * (AS_ELEMS + BS_ELEMS) * 2;
constexpr int CS_BYTES = BM * CS_LD * 4;
constexpr int SMEM_BYTES = PIPE_BYTES > CS_BYTES ? PIPE_BYTES : CS_BYTES;
}  // namespace gk

__device__ __forceinline__ uint32_t smem_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int NN>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(NN)); }

__device__ __forceinline__ void ldm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void ldm_x2t(uint32_t& r0, uint32_t& r1, uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(a));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// A tile: BM x BK halves, 16B per thread per chunk (512 chunks over 256 threads)
__device__ __forceinline__ void load_A(__half* As, const __half* __restrict__ A, int bm, int k0, int tid) {
    using namespace gk;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = tid + i * THREADS;
        const int r = c >> 2;
        const int cg = (c & 3) * 8;
        cp_async16(smem_addr(&As[r * AS_LD + cg]), A + (std::size_t)(bm + r) * K + k0 + cg);
    }
}
// B tile: BK x BN halves
__device__ __forceinline__ void load_B(__half* Bs, const __half* __restrict__ B, int bn, int k0, int tid) {
    using namespace gk;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int c = tid + i * THREADS;
        const int r = c >> 4;
        const int cg = (c & 15) * 8;
        cp_async16(smem_addr(&Bs[r * BS_LD + cg]), B + (std::size_t)(k0 + r) * N + bn + cg);
    }
}

__global__ void __launch_bounds__(gk::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gk;
    extern __shared__ __align__(16) char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);
    __half* Bs = As + STAGES * AS_ELEMS;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp >> 2;   // 0..1
    const int wn = warp & 3;    // 0..3
    const int bm = blockIdx.y * BM;
    const int bn = blockIdx.x * BN;
    const int kbase = blockIdx.z * KCHUNK;
    constexpr int NK = KCHUNK / BK;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        load_A(As + s * AS_ELEMS, A, bm, kbase + s * BK, tid);
        load_B(Bs + s * BS_ELEMS, B, bn, kbase + s * BK, tid);
        cp_commit();
    }

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    const int a_row = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int a_col = 8 * (lane >> 4);
    const int b_row = (lane & 7) + 8 * ((lane >> 3) & 1);
    const uint32_t a_base = smem_addr(As) + (uint32_t)(wm * 64 + a_row) * (AS_LD * 2) + (uint32_t)(a_col * 2);
    const uint32_t b_base = smem_addr(Bs) + (uint32_t)(b_row * BS_LD * 2) + (uint32_t)(wn * 32 + 0) * 2;

    for (int it = 0; it < NK; ++it) {
        cp_wait<STAGES - 2>();
        __syncthreads();

        const int pf = it + STAGES - 1;
        if (pf < NK) {
            const int s = pf % STAGES;
            load_A(As + s * AS_ELEMS, A, bm, kbase + pf * BK, tid);
            load_B(Bs + s * BS_ELEMS, B, bn, kbase + pf * BK, tid);
        }
        cp_commit();

        const int s = it % STAGES;
        const uint32_t sa = a_base + (uint32_t)s * (AS_ELEMS * 2);
        const uint32_t sb = b_base + (uint32_t)s * (BS_ELEMS * 2);

#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
            uint32_t a[4][4];
            uint32_t b[4][2];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t ad = sa + (uint32_t)(i * 16 * AS_LD * 2) + (uint32_t)(kk * 32);
                ldm_x4(a[i][0], a[i][1], a[i][2], a[i][3], ad);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t bd = sb + (uint32_t)(kk * 16 * BS_LD * 2) + (uint32_t)(j * 16);
                ldm_x2t(b[j][0], b[j][1], bd);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) mma16816(acc[i][j], a[i], b[j]);
        }
    }

    __syncthreads();
    float* Cs = reinterpret_cast<float*>(smem_raw);
    const int cr = lane >> 2;
    const int cc = 2 * (lane & 3);
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r0 = wm * 64 + i * 16 + cr;
            const int c0 = wn * 32 + j * 8 + cc;
            Cs[r0 * CS_LD + c0] = acc[i][j][0];
            Cs[r0 * CS_LD + c0 + 1] = acc[i][j][1];
            Cs[(r0 + 8) * CS_LD + c0] = acc[i][j][2];
            Cs[(r0 + 8) * CS_LD + c0 + 1] = acc[i][j][3];
        }
    __syncthreads();

#pragma unroll
    for (int idx = tid; idx < BM * BN / 4; idx += THREADS) {
        const int r = idx >> 5;             // BN/4 = 32
        const int c = (idx & 31) * 4;
        float* dst = C + (std::size_t)(bm + r) * N + bn + c;
        const float4 v = *reinterpret_cast<const float4*>(&Cs[r * CS_LD + c]);
        atomicAdd(dst + 0, v.x);
        atomicAdd(dst + 1, v.y);
        atomicAdd(dst + 2, v.z);
        atomicAdd(dst + 3, v.w);
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gk;
    cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    cudaMemsetAsync(C, 0, (std::size_t)M * N * sizeof(float), stream);
    const dim3 grid(N / BN, M / BM, SPLIT);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
