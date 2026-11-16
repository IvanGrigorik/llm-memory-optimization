// FP16 x FP16 -> FP32 GEMM, M=32, N=28672, K=8192. Streams B once (memory-bound).
// Split-K by 2: block (x,y) covers 128 columns and K-half y, so each block streams
// contiguous row halves. Partial tiles go to a static workspace; the second block to
// finish for a tile adds the two halves and writes C (counter resets itself).
// cp.async 2-stage pipeline, BK=32, swizzled smem, mma.sync m16n8k16, FP32 accumulate.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gemm_baseline {
constexpr int M = 32, N = 28672, K = 8192;
constexpr int BN = 128, BK = 32, STAGES = 2, THREADS = 128, SPLIT = 2;  // 4 warps, 32 cols each
constexpr int KS = K / SPLIT;
constexpr int NTILES = N / BN;
static_assert(N % BN == 0 && K % (BK * SPLIT) == 0, "tile divisibility");
}  // namespace gemm_baseline

__device__ float g_ws[gemm_baseline::SPLIT * gemm_baseline::NTILES * gemm_baseline::M * gemm_baseline::BN];
__device__ unsigned int g_cnt[gemm_baseline::NTILES];

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int P>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(P)); }

__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__global__ void __launch_bounds__(128) gemm_kernel(const __half* __restrict__ A, const __half* __restrict__ B,
                                                   float* __restrict__ C) {
    using namespace gemm_baseline;
    __shared__ __align__(128) __half As[STAGES][M][BK];   // 64 B rows, swizzled by (row>>1)&3
    __shared__ __align__(128) __half Bs[STAGES][BK][BN];  // 256 B rows, swizzled by k&7
    __shared__ unsigned int last_flag;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int tile = blockIdx.x, split = blockIdx.y;
    const int bn = tile * BN;
    const int kbase = split * KS;

    auto load_stage = [&](int s, int kt) {
        const int k0 = kbase + kt * BK;
#pragma unroll
        for (int i = 0; i < 4; ++i) {  // 512 chunks of B
            const int q = tid + i * THREADS;
            const int r = q >> 4, c = q & 15;
            const __half* src = B + static_cast<size_t>(k0 + r) * N + bn + c * 8;
            cp_async16(smem_u32(&Bs[s][r][(c ^ (r & 7)) * 8]), src);
        }
        {  // 128 chunks of A
            const int r = tid >> 2, c = tid & 3;
            const __half* src = A + static_cast<size_t>(r) * K + k0 + c * 8;
            cp_async16(smem_u32(&As[s][r][(c ^ ((r >> 1) & 3)) * 8]), src);
        }
    };

    float acc[2][4][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

    load_stage(0, 0);
    cp_commit();

    constexpr int NK = KS / BK;
    for (int kt = 0; kt < NK; ++kt) {
        cp_wait<0>();
        __syncthreads();
        if (kt + 1 < NK) load_stage((kt + 1) % STAGES, kt + 1);
        cp_commit();
        const int s = kt % STAGES;
#pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks) {
            uint32_t a[2][4];
            uint32_t br[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int row = mt * 16 + (lane & 15);
                const int kc = ks * 2 + (lane >> 4);
                const int pc = kc ^ ((row >> 1) & 3);
                ldsm_x4(a[mt], smem_u32(&As[s][row][pc * 8]));
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int idx = lane >> 3;
                const int k = ks * 16 + (idx & 1) * 8 + (lane & 7);
                const int chunk = warp * 4 + h * 2 + (idx >> 1);
                const int pc = chunk ^ (k & 7);
                ldsm_x4_t(br[h], smem_u32(&Bs[s][k][pc * 8]));
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    mma16816(acc[mt][nt], a[mt], br[nt >> 1][(nt & 1) * 2], br[nt >> 1][(nt & 1) * 2 + 1]);
        }
    }

    const int gr = lane >> 2, gc = (lane & 3) * 2;
    float* mine = g_ws + static_cast<size_t>(split * NTILES + tile) * (M * BN);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int row = mt * 16 + gr, col = warp * 32 + nt * 8 + gc;
            *reinterpret_cast<float2*>(&mine[row * BN + col]) = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
            *reinterpret_cast<float2*>(&mine[(row + 8) * BN + col]) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
        }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned int old = atomicAdd(&g_cnt[tile], 1u);
        last_flag = (old == SPLIT - 1) ? 1u : 0u;
    }
    __syncthreads();
    if (!last_flag) return;
    __threadfence();

    const float* other = g_ws + static_cast<size_t>((1 - split) * NTILES + tile) * (M * BN);
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int row = mt * 16 + gr, col = warp * 32 + nt * 8 + gc;
            const float2 o0 = __ldcg(reinterpret_cast<const float2*>(&other[row * BN + col]));
            const float2 o1 = __ldcg(reinterpret_cast<const float2*>(&other[(row + 8) * BN + col]));
            *reinterpret_cast<float2*>(&C[static_cast<size_t>(row) * N + bn + col]) =
                make_float2(acc[mt][nt][0] + o0.x, acc[mt][nt][1] + o0.y);
            *reinterpret_cast<float2*>(&C[static_cast<size_t>(row + 8) * N + bn + col]) =
                make_float2(acc[mt][nt][2] + o1.x, acc[mt][nt][3] + o1.y);
        }
    if (tid == 0) g_cnt[tile] = 0u;
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_baseline;
    const dim3 grid(NTILES, SPLIT);
    gemm_kernel<<<grid, THREADS, 0, stream>>>(A, B, C);
}
