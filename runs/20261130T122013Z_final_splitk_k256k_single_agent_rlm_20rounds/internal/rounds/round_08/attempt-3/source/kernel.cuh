
// FP16xFP16 -> FP32 GEMM, single shape M=N=1024, K=262144, sm_89.
// Round 8: same 256x128 output tile and 16 warps of 32x64 as round 4, but
// BK=32 with 4 cp.async stages (96 KB) instead of BK=64 with 2 stages.
// Round 4's 54% barrier-stall share came from having only one stage of
// prefetch: a 48 KB stage load takes about as long as one k-tile of mma work.
// With 4 half-size stages the load has three k-steps of slack.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gk {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 256, BN = 128, BK = 32;
constexpr int THREADS = 512;
constexpr int STAGES = 4;
constexpr int SPLIT = 4;
constexpr int KCHUNK = K / SPLIT;      // 65536
constexpr int NK = KCHUNK / BK;        // 2048
constexpr int A_HALVES = BM * BK;      // 8192 halves = 16 KB
constexpr int B_HALVES = BK * BN;      // 4096 halves = 8 KB
constexpr int STAGE_BYTES = (A_HALVES + B_HALVES) * 2;   // 24576
constexpr int SMEM_BYTES = STAGES * STAGE_BYTES;         // 98304
constexpr int CPLANES = SPLIT;
}  // namespace gk

__device__ float g_ws[gk::CPLANES * gk::M * gk::N];   // 16 MiB split-K scratch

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
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldm_x4t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__global__ void __launch_bounds__(gk::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gk;
    extern __shared__ __align__(16) char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);
    __half* Bs = As + STAGES * A_HALVES;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 1, wn = warp & 1;          // 8 x 2 warp grid, 32x64 each
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN, z = blockIdx.z;
    const int kbase = z * KCHUNK;

    // cp.async addressing (per-thread constant, affine in stage and k-tile)
    const int a_row = tid >> 1;                        // 0..255
    const int a_q = tid & 1;                           // 2 of the 4 chunks
    const uint32_t a_soff = smem_addr(As) + (uint32_t)((a_row * 4 + (a_q ^ (a_row & 3))) * 16);
    const uint32_t a_soff2 = smem_addr(As) + (uint32_t)((a_row * 4 + ((a_q + 2) ^ (a_row & 3))) * 16);
    const __half* a_gbase = A + (std::size_t)(bm + a_row) * K + kbase + a_q * 8;
    const int b_row = tid >> 4;                        // 0..31
    const int b_q = tid & 15;
    const uint32_t b_soff = smem_addr(Bs) + (uint32_t)((b_row * 16 + (b_q ^ (b_row & 7))) * 16);
    const __half* b_gbase = B + (std::size_t)(kbase + b_row) * N + bn + b_q * 8;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        const uint32_t soa = (uint32_t)s * 16384u;
        const uint32_t sob = (uint32_t)s * 8192u;
        cp_async16(a_soff + soa, a_gbase + s * BK);
        cp_async16(a_soff2 + soa, a_gbase + s * BK + 16);
        cp_async16(b_soff + sob, b_gbase + (std::size_t)s * BK * N);
        cp_commit();
    }

    float acc[2][8][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    // ldmatrix addressing: lane -> (row, 8-half chunk) with XOR swizzle
    const int lrow = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int lchunk = lane >> 4;
    const int m7 = lane & 7;
    uint32_t ab[2], bb[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) ab[i] = smem_addr(As) + (uint32_t)((wm * 32 + i * 16 + lrow) * 64);
#pragma unroll
    for (int p = 0; p < 4; ++p)
        bb[p] = smem_addr(Bs) + (uint32_t)(lrow * 256 + (((wn * 8 + 2 * p + lchunk) ^ m7) * 16));

    int sw = STAGES - 1, cs = 0;

    for (int it = 0; it < NK; ++it) {
        cp_wait<STAGES - 2>();
        __syncthreads();

        const int pf = it + STAGES - 1;
        if (pf < NK) {
            const uint32_t soa = (uint32_t)sw * 16384u;
            const uint32_t sob = (uint32_t)sw * 8192u;
            cp_async16(a_soff + soa, a_gbase + pf * BK);
            cp_async16(a_soff2 + soa, a_gbase + pf * BK + 16);
            cp_async16(b_soff + sob, b_gbase + (std::size_t)pf * BK * N);
            sw = (sw + 1 == STAGES) ? 0 : sw + 1;
        }
        cp_commit();

        const uint32_t soa = (uint32_t)cs * 16384u;
        const uint32_t sob = (uint32_t)cs * 8192u;
        cs = (cs + 1 == STAGES) ? 0 : cs + 1;

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            uint32_t a[2][4], b[8][2];
            const uint32_t koff = (uint32_t)(ks * 4096);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t r = (uint32_t)(wm * 32 + i * 16 + lrow);
                ldm_x4(a[i][0], a[i][1], a[i][2], a[i][3],
                       smem_addr(As) + soa + r * 64 + (uint32_t)(((2 * ks + lchunk) ^ (r & 3)) * 16));
            }
            ldm_x4t(b[0][0], b[0][1], b[1][0], b[1][1], bb[0] + sob + koff);
            ldm_x4t(b[2][0], b[2][1], b[3][0], b[3][1], bb[1] + sob + koff);
            ldm_x4t(b[4][0], b[4][1], b[5][0], b[5][1], bb[2] + sob + koff);
            ldm_x4t(b[6][0], b[6][1], b[7][0], b[7][1], bb[3] + sob + koff);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) mma16816(acc[i][j], a[i], b[j]);
        }
    }

    // epilogue: plain float2 stores into the split-K scratch (no atomics)
    float* W = g_ws + (std::size_t)z * M * N;
    const int cr = lane >> 2, cc = 2 * (lane & 3);
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int r0 = bm + wm * 32 + i * 16 + cr;
            const int c0 = bn + wn * 64 + j * 8 + cc;
            *reinterpret_cast<float2*>(W + (std::size_t)r0 * N + c0) =
                make_float2(acc[i][j][0], acc[i][j][1]);
            *reinterpret_cast<float2*>(W + (std::size_t)(r0 + 8) * N + c0) =
                make_float2(acc[i][j][2], acc[i][j][3]);
        }
}

__global__ void reduce_kernel(float* __restrict__ C) {
    using namespace gk;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (M * N) / 4) return;
    const float4* w = reinterpret_cast<const float4*>(g_ws);
    const int n = (M * N) / 4;
    float4 o = w[i];
#pragma unroll
    for (int p = 1; p < CPLANES; ++p) {
        const float4 y = w[p * n + i];
        o.x += y.x; o.y += y.y; o.z += y.z; o.w += y.w;
    }
    reinterpret_cast<float4*>(C)[i] = o;
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gk;
    static bool init = false;
    if (!init) {
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        init = true;
    }
    const dim3 grid(N / BN, M / BM, SPLIT);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
    reduce_kernel<<<(M * N / 4 + 255) / 256, 256, 0, stream>>>(C);
}
