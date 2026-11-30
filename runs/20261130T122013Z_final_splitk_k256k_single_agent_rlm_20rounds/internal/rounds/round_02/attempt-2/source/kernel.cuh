
// FP16xFP16 -> FP32 GEMM, single shape M=N=1024, K=262144, sm_89.
// Round 2: BK=64 with XOR-swizzled 16B-chunk shared layout (no padding: cp.async
// stores and ldmatrix are both 128B-contiguous/conflict-free), B fragments via
// ldmatrix.x4.trans, register double-buffered fragments (load k+1 while mma k),
// and split-K=2 reduced by a second kernel into a device scratch buffer, so the
// timed path has no cudaMemsetAsync.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gk {
constexpr int M = 1024, N = 1024, K = 262144;
constexpr int BM = 128, BN = 128, BK = 64;
constexpr int THREADS = 256;
constexpr int STAGES = 3;
constexpr int SPLIT = 2;
constexpr int KCHUNK = K / SPLIT;      // 131072
constexpr int NK = KCHUNK / BK;        // 2048
constexpr int A_HALVES = BM * BK;      // 8192 halves = 16 KB
constexpr int B_HALVES = BK * BN;      // 8192 halves = 16 KB
constexpr int STAGE_BYTES = (A_HALVES + B_HALVES) * 2;   // 32768
constexpr int SMEM_BYTES = STAGES * STAGE_BYTES;         // 98304
constexpr int CPLANES = SPLIT;
}  // namespace gk

__device__ float g_ws[gk::CPLANES * gk::M * gk::N];   // 8 MiB split-K scratch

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

// Load one k-step (16 halves of k) of A and B fragments from the swizzled tile.
template <int KS>
__device__ __forceinline__ void load_frags(uint32_t a[4][4], uint32_t b[4][2],
                                           const uint32_t* ab, const uint32_t* bb, const uint32_t* cx) {
#pragma unroll
    for (int i = 0; i < 4; ++i) ldm_x4(a[i][0], a[i][1], a[i][2], a[i][3], ab[i] + cx[KS]);
    ldm_x4t(b[0][0], b[0][1], b[1][0], b[1][1], bb[0] + 4096u * KS);
    ldm_x4t(b[2][0], b[2][1], b[3][0], b[3][1], bb[1] + 4096u * KS);
}
__device__ __forceinline__ void mma_all(float acc[4][4][4], const uint32_t a[4][4], const uint32_t b[4][2]) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) mma16816(acc[i][j], a[i], b[j]);
}

__global__ void __launch_bounds__(gk::THREADS, 1)
gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B, float* __restrict__ C) {
    using namespace gk;
    extern __shared__ __align__(16) char smem_raw[];
    __half* As = reinterpret_cast<__half*>(smem_raw);
    __half* Bs = As + STAGES * A_HALVES;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, wn = warp & 3;
    const int bm = blockIdx.y * BM, bn = blockIdx.x * BN, z = blockIdx.z;
    const int kbase = z * KCHUNK;

    // ---- cp.async source/destination (per-thread constant, affine in i and stage)
    const int a_row = tid >> 3;               // 0..31, +32*i
    const int a_q = tid & 7;                  // chunk inside the row
    const uint32_t a_soff = smem_addr(As) + (uint32_t)((a_row * 8 + (a_q ^ (a_row & 7))) * 16);
    const __half* a_gbase = A + (std::size_t)(bm + a_row) * K + kbase + a_q * 8;
    const int b_row = tid >> 4;               // 0..15, +16*i
    const int b_q = tid & 15;
    const uint32_t b_soff = smem_addr(Bs) + (uint32_t)((b_row * 16 + (b_q ^ (b_row & 7))) * 16);
    const __half* b_gbase = B + (std::size_t)(kbase + b_row) * N + bn + b_q * 8;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        const uint32_t so = (uint32_t)s * 16384u;
#pragma unroll
        for (int i = 0; i < 4; ++i) cp_async16(a_soff + so + (uint32_t)i * 4096u, a_gbase + s * BK + i * 32 * K);
#pragma unroll
        for (int i = 0; i < 4; ++i) cp_async16(b_soff + so + (uint32_t)i * 4096u, b_gbase + s * BK * N + i * 16 * N);
        cp_commit();
    }

    float acc[4][4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    // ---- ldmatrix addressing: lane -> (row, 8-half chunk) with XOR swizzle
    const int lrow = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int lchunk = lane >> 4;
    const int m7 = lane & 7;
    uint32_t cx[4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) cx[ks] = (uint32_t)(((2 * ks + lchunk) ^ m7) * 16);
    uint32_t ab[4], bb[2];
#pragma unroll
    for (int i = 0; i < 4; ++i) ab[i] = smem_addr(As) + (uint32_t)((wm * 64 + i * 16 + lrow) * 128);
    bb[0] = smem_addr(Bs) + (uint32_t)(lrow * 256 + (((wn * 4 + 0 + lchunk) ^ m7) * 16));
    bb[1] = smem_addr(Bs) + (uint32_t)(lrow * 256 + (((wn * 4 + 2 + lchunk) ^ m7) * 16));

    uint32_t fa0[4][4], fb0[4][2], fa1[4][4], fb1[4][2];
    int sw = STAGES - 1;

    for (int it = 0; it < NK; ++it) {
        cp_wait<STAGES - 2>();
        __syncthreads();

        const int pf = it + STAGES - 1;
        if (pf < NK) {
            const uint32_t so = (uint32_t)sw * 16384u;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                cp_async16(a_soff + so + (uint32_t)i * 4096u, a_gbase + pf * BK + i * 32 * K);
#pragma unroll
            for (int i = 0; i < 4; ++i)
                cp_async16(b_soff + so + (uint32_t)i * 4096u, b_gbase + pf * BK * N + i * 16 * N);
            sw = (sw + 1 == STAGES) ? 0 : sw + 1;
        }
        cp_commit();

        const uint32_t so = (uint32_t)(it % STAGES) * 16384u;
        uint32_t ab_s[4], bb_s[2];
#pragma unroll
        for (int i = 0; i < 4; ++i) ab_s[i] = ab[i] + so;
        bb_s[0] = bb[0] + so;
        bb_s[1] = bb[1] + so;

        load_frags<0>(fa0, fb0, ab_s, bb_s, cx);
        load_frags<1>(fa1, fb1, ab_s, bb_s, cx);
        mma_all(acc, fa0, fb0);
        load_frags<2>(fa0, fb0, ab_s, bb_s, cx);
        mma_all(acc, fa1, fb1);
        load_frags<3>(fa1, fb1, ab_s, bb_s, cx);
        mma_all(acc, fa0, fb0);
        mma_all(acc, fa1, fb1);
    }

    // ---- epilogue: plain float2 stores into the split-K scratch (no atomics)
    float* W = g_ws + (std::size_t)z * M * N;
    const int cr = lane >> 2, cc = 2 * (lane & 3);
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r0 = bm + wm * 64 + i * 16 + cr;
            const int c0 = bn + wn * 32 + j * 8 + cc;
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
    const float4 x = reinterpret_cast<const float4*>(g_ws)[i];
    const float4 y = reinterpret_cast<const float4*>(g_ws + (std::size_t)M * N)[i];
    float4 o;
    o.x = x.x + y.x; o.y = x.y + y.y; o.z = x.z + y.z; o.w = x.w + y.w;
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
