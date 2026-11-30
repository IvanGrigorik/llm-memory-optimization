
// FP16xFP16 -> FP32 GEMM, single shape M=N=1024, K=262144, sm_89.
// Round 18 (refinement of round 4): 256x128 block tile (only 32 output tiles -> 25% less L2 traffic than
// 128x128), 512 threads = 16 warps in an 8x2 grid of 32x64 warp tiles (4 warps
// per scheduler, same 0.375 ldmatrix/mma ratio as round 2), 2-stage cp.async
// pipeline (one k-tile of compute, 4096 cycles, fully hides the 48 KB load),
// XOR-swizzled 16B-chunk shared layout, split-K=4 reduced by a second kernel.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gk {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 256, BN = 128, BK = 64;
constexpr int THREADS = 512;
constexpr int STAGES = 2;
constexpr int SPLIT = 4;
constexpr int KCHUNK = K / SPLIT;      // 65536
constexpr int NK = KCHUNK / BK;        // 1024
constexpr int A_HALVES = BM * BK;      // 16384 halves = 32 KB
constexpr int B_HALVES = BK * BN;      // 8192 halves = 16 KB
constexpr int STAGE_BYTES = (A_HALVES + B_HALVES) * 2;   // 49152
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

    // cp.async addressing: per-thread constant, affine in stage and k-tile
    const int a_row = tid >> 3;                        // 0..63, +64/+128/+192
    const int a_q = tid & 7;
    const uint32_t a_soff = smem_addr(As) + (uint32_t)((a_row * 8 + (a_q ^ (a_row & 7))) * 16);
    const __half* a_gbase = A + (std::size_t)(bm + a_row) * K + kbase + a_q * 8;
    const int b_row = tid >> 4;                        // 0..31, +32
    const int b_q = tid & 15;
    const uint32_t b_soff = smem_addr(Bs) + (uint32_t)((b_row * 16 + (b_q ^ (b_row & 7))) * 16);
    const __half* b_gbase = B + (std::size_t)(kbase + b_row) * N + bn + b_q * 8;

    // prologue: fill stage 0
#pragma unroll
    for (int i = 0; i < 4; ++i) cp_async16(a_soff + (uint32_t)i * 8192u, a_gbase + i * 64 * K);
#pragma unroll
    for (int i = 0; i < 2; ++i) cp_async16(b_soff + (uint32_t)i * 8192u, b_gbase + i * 32 * N);
    cp_commit();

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
    uint32_t cx[4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) cx[ks] = (uint32_t)(((2 * ks + lchunk) ^ m7) * 16);
    uint32_t ab[2], bb[4];
#pragma unroll
    for (int i = 0; i < 2; ++i) ab[i] = smem_addr(As) + (uint32_t)((wm * 32 + i * 16 + lrow) * 128);
#pragma unroll
    for (int p = 0; p < 4; ++p)
        bb[p] = smem_addr(Bs) + (uint32_t)(lrow * 256 + (((wn * 8 + 2 * p + lchunk) ^ m7) * 16));

    #pragma unroll 2
    for (int it = 0; it < NK; ++it) {
        cp_wait<0>();
        __syncthreads();

        const int pf = it + 1;
        if (pf < NK) {
            const uint32_t soa = (uint32_t)(pf & 1) * 32768u;
            const uint32_t sob = (uint32_t)(pf & 1) * 16384u;
#pragma unroll
            for (int i = 0; i < 4; ++i) cp_async16(a_soff + soa + (uint32_t)i * 8192u, a_gbase + pf * BK + i * 64 * K);
#pragma unroll
            for (int i = 0; i < 2; ++i) cp_async16(b_soff + sob + (uint32_t)i * 8192u, b_gbase + pf * BK * N + i * 32 * N);
        }
        cp_commit();

        const uint32_t soa = (uint32_t)(it & 1) * 32768u;
        const uint32_t sob = (uint32_t)(it & 1) * 16384u;
        uint32_t ab_s[2], bb_s[4];
#pragma unroll
        for (int i = 0; i < 2; ++i) ab_s[i] = ab[i] + soa;
#pragma unroll
        for (int p = 0; p < 4; ++p) bb_s[p] = bb[p] + sob;

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a[2][4], b[8][2];
            ldm_x4(a[0][0], a[0][1], a[0][2], a[0][3], ab_s[0] + cx[ks]);
            ldm_x4(a[1][0], a[1][1], a[1][2], a[1][3], ab_s[1] + cx[ks]);
            const uint32_t kso = (uint32_t)(ks * 4096);
            ldm_x4t(b[0][0], b[0][1], b[1][0], b[1][1], bb_s[0] + kso);
            ldm_x4t(b[2][0], b[2][1], b[3][0], b[3][1], bb_s[1] + kso);
            ldm_x4t(b[4][0], b[4][1], b[5][0], b[5][1], bb_s[2] + kso);
            ldm_x4t(b[6][0], b[6][1], b[7][0], b[7][1], bb_s[3] + kso);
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
            asm volatile("st.global.cs.v2.f32 [%0], {%1,%2};" ::"l"(W + (std::size_t)r0 * N + c0),
                         "f"(acc[i][j][0]), "f"(acc[i][j][1]));
            asm volatile("st.global.cs.v2.f32 [%0], {%1,%2};" ::"l"(W + (std::size_t)(r0 + 8) * N + c0),
                         "f"(acc[i][j][2]), "f"(acc[i][j][3]));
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
        cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        init = true;
    }
    const dim3 grid(N / BN, M / BM, SPLIT);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
    reduce_kernel<<<(M * N / 4 + 255) / 256, 256, 0, stream>>>(C);
}
