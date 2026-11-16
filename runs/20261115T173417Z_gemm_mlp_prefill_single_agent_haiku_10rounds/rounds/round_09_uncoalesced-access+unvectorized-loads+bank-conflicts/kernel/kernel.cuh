// FP16 x FP16 -> FP32 GEMM, C = A*B, M=8192 N=28672 K=8192, row-major.
// mma.sync m16n8k16 tensor-core kernel: 128x256x64 block tile, 8 warps (64x64 each),
// 2-stage cp.async double buffer (96 KB smem), XOR-swizzled ldmatrix fragments,
// register double-buffering across k16 steps, grouped block order (16 M x 7 N tiles per group).
// Epilogue: accumulators staged through shared memory (reusing the pipeline buffers) and
// written with 16-byte streaming stores, two 32-row passes per warp.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gemm_cfg {
constexpr int M = 8192, N = 28672, K = 8192;
constexpr int BM = 128, BN = 256, BK = 64;
constexpr int STAGES = 2;
constexpr int THREADS = 256;
constexpr int A_BYTES = BM * BK * 2;                 // 16 KB
constexpr int B_BYTES = BK * BN * 2;                 // 32 KB
constexpr int STAGE_BYTES = A_BYTES + B_BYTES;       // 48 KB
constexpr int SMEM_BYTES = STAGES * STAGE_BYTES;     // 96 KB
constexpr int KT = K / BK;                           // 128
constexpr int MT = M / BM;                           // 64
constexpr int NT = N / BN;                           // 112
constexpr int GM = 16, GN = 7;                       // group of tiles (112 blocks)
constexpr int EPI_LD = 72;                           // padded smem row stride (floats) for epilogue
constexpr int EPI_WARP_BYTES = 32 * EPI_LD * 4;      // 9216 B per warp per pass
static_assert(MT % GM == 0 && NT % GN == 0, "grouping must tile the grid");
static_assert(8 * EPI_WARP_BYTES <= SMEM_BYTES, "epilogue staging must fit in pipeline smem");
}  // namespace gemm_cfg

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int n>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(n)); }

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void mma_16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Streaming 16-byte store, evict-first in L2.
__device__ __forceinline__ void st_cs_f4(float* p, float x, float y, float z, float w) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(p), "f"(x), "f"(y), "f"(z), "f"(w)
                 : "memory");
}

// A fragments for k16 step kk (kk in 0..3) from a stage: row stride 128 B, 8 chunks, swizzle kc ^ (row&7).
__device__ __forceinline__ void load_a_frag(uint32_t (&af)[4][4], uint32_t sA, int wm, int lane, int kk) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi) {
        const int row = wm * 64 + mi * 16 + (lane & 15);
        const int kc = kk * 2 + (lane >> 4);
        ldmatrix_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                    sA + row * 128 + ((kc ^ (row & 7)) << 4));
    }
}
// B fragments for k16 step kk: row stride 512 B, 32 chunks, swizzle nc ^ (k&7).
__device__ __forceinline__ void load_b_frag(uint32_t (&bf)[8][2], uint32_t sB, int wn, int lane, int kk) {
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
        const int kr = kk * 16 + (lane & 15);
        const int nc = wn * 8 + nj * 2 + (lane >> 4);
        ldmatrix_x4_trans(bf[2 * nj][0], bf[2 * nj][1], bf[2 * nj + 1][0], bf[2 * nj + 1][1],
                          sB + kr * (gemm_cfg::BN * 2) + ((nc ^ (kr & 7)) << 4));
    }
}
__device__ __forceinline__ void mma_block(float (&acc)[4][8][4], const uint32_t (&af)[4][4], const uint32_t (&bf)[8][2]) {
#pragma unroll
    for (int mi = 0; mi < 4; ++mi)
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) mma_16816(acc[mi][ni], af[mi], bf[ni][0], bf[ni][1]);
}

__global__ void __launch_bounds__(gemm_cfg::THREADS, 1) gemm_kernel(const __half* __restrict__ A,
                                                                    const __half* __restrict__ B,
                                                                    float* __restrict__ C) {
    using namespace gemm_cfg;
    extern __shared__ __align__(128) unsigned char smem_raw[];
    const uint32_t sbase = smem_u32(smem_raw);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp & 1;   // 2 warps along M (64 rows each)
    const int wn = warp >> 1;  // 4 warps along N (64 cols each)

    const int b = blockIdx.x;
    const int g = b / (GM * GN), i = b % (GM * GN);
    const int gmg = g / (NT / GN), gng = g % (NT / GN);
    const int mt = gmg * GM + (i & (GM - 1));
    const int nt = gng * GN + (i / GM);
    const int bm = mt * BM, bn = nt * BN;

    const __half* Ablk = A + static_cast<size_t>(bm) * K;
    const __half* Bblk = B + bn;

    auto load_stage = [&](int stage, int kt) {
        const int k0 = kt * BK;
        const uint32_t sA = sbase + stage * STAGE_BYTES;
        const uint32_t sB = sA + A_BYTES;
#pragma unroll
        for (int j = 0; j < 4; ++j) {          // A: 128 rows x 8 chunks
            const int id = tid + j * THREADS;
            const int row = id >> 3, kc = id & 7;
            cp_async16(sA + row * 128 + ((kc ^ (row & 7)) << 4),
                       Ablk + static_cast<size_t>(row) * K + k0 + kc * 8);
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {          // B: 64 rows x 32 chunks
            const int id = tid + j * THREADS;
            const int kr = id >> 5, nc = id & 31;
            cp_async16(sB + kr * (BN * 2) + ((nc ^ (kr & 7)) << 4),
                       Bblk + static_cast<size_t>(k0 + kr) * N + nc * 8);
        }
    };

    float acc[4][8][4];
#pragma unroll
    for (int a = 0; a < 4; ++a)
#pragma unroll
        for (int c = 0; c < 8; ++c)
#pragma unroll
            for (int d = 0; d < 4; ++d) acc[a][c][d] = 0.f;

    load_stage(0, 0);
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    uint32_t af0[4][4], bf0[8][2], af1[4][4], bf1[8][2];
    load_a_frag(af0, sbase, wm, lane, 0);
    load_b_frag(bf0, sbase + A_BYTES, wn, lane, 0);

    for (int kt = 0; kt < KT; ++kt) {
        const uint32_t sA = sbase + (kt & 1) * STAGE_BYTES;
        const uint32_t sB = sA + A_BYTES;
        if (kt + 1 < KT) load_stage((kt + 1) & 1, kt + 1);
        cp_commit();

        load_a_frag(af1, sA, wm, lane, 1);
        load_b_frag(bf1, sB, wn, lane, 1);
        mma_block(acc, af0, bf0);
        load_a_frag(af0, sA, wm, lane, 2);
        load_b_frag(bf0, sB, wn, lane, 2);
        mma_block(acc, af1, bf1);
        load_a_frag(af1, sA, wm, lane, 3);
        load_b_frag(bf1, sB, wn, lane, 3);
        mma_block(acc, af0, bf0);

        if (kt + 1 < KT) {
            cp_wait<0>();
            __syncthreads();
            const uint32_t nA = sbase + ((kt + 1) & 1) * STAGE_BYTES;
            load_a_frag(af0, nA, wm, lane, 0);
            load_b_frag(bf0, nA + A_BYTES, wn, lane, 0);
        }
        mma_block(acc, af1, bf1);
    }

    // Epilogue: all warps must finish reading the pipeline buffers before they are reused as staging.
    __syncthreads();
    float* stage = reinterpret_cast<float*>(smem_raw) + warp * (EPI_WARP_BYTES / 4);
#pragma unroll
    for (int p = 0; p < 2; ++p) {              // pass p covers m-tiles 2p and 2p+1 (32 rows)
#pragma unroll
        for (int ml = 0; ml < 2; ++ml)
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int r = ml * 16 + (lane >> 2);
                const int c = ni * 8 + (lane & 3) * 2;
                const int mi = 2 * p + ml;
                *reinterpret_cast<float2*>(stage + r * EPI_LD + c) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                *reinterpret_cast<float2*>(stage + (r + 8) * EPI_LD + c) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
            }
        __syncwarp();
        const int rowbase = bm + wm * 64 + p * 32;
        const int colbase = bn + wn * 64;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const int idx = k * 32 + lane;     // 512 float4 per warp pass
            const int r = idx >> 4, c4 = idx & 15;
            const float4 v = *reinterpret_cast<const float4*>(stage + r * EPI_LD + c4 * 4);
            st_cs_f4(C + static_cast<size_t>(rowbase + r) * N + colbase + c4 * 4, v.x, v.y, v.z, v.w);
        }
        __syncwarp();
    }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_cfg;
    cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    const dim3 grid(MT * NT);
    gemm_kernel<<<grid, THREADS, SMEM_BYTES, stream>>>(A, B, C);
}
