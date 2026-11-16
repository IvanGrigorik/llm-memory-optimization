// FP16 x FP16 -> FP32 GEMM, M=32, N=28672, K=8192. Streams B once (memory-bound).
// Each block: 64 output columns over full K. cp.async 3-stage pipeline, BK=32,
// B loads use an L2 evict-first hint (B is streamed once) so A stays cached.
// XOR-swizzled smem for conflict-free ldmatrix, mma.sync m16n8k16 with FP32 accumulate.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace gemm_baseline {
constexpr int M = 32, N = 28672, K = 8192;
constexpr int BN = 64, BK = 32, STAGES = 3, THREADS = 128;  // 4 warps, 16 cols each
static_assert(N % BN == 0 && K % BK == 0, "N and K must be multiples of the tile");
}  // namespace gemm_baseline

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_async16_evict_first(uint32_t dst, const void* src, uint64_t pol) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "l"(pol));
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
    __shared__ __align__(128) __half As[STAGES][M][BK];
    __shared__ __align__(128) __half Bs[STAGES][BK][BN];

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int bn = blockIdx.x * BN;

    uint64_t pol_first;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_first));

    auto load_stage = [&](int s, int kt) {
        const int k0 = kt * BK;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int q = tid + i * THREADS;
            const int r = q >> 3, c = q & 7;
            const __half* src = B + static_cast<size_t>(k0 + r) * N + bn + c * 8;
            cp_async16_evict_first(smem_u32(&Bs[s][r][(c ^ (r & 7)) * 8]), src, pol_first);
        }
        {
            const int r = tid >> 2, c = tid & 3;
            const __half* src = A + static_cast<size_t>(r) * K + k0 + c * 8;
            cp_async16(smem_u32(&As[s][r][(c ^ ((r >> 1) & 3)) * 8]), src);
        }
    };

    float acc[2][2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.0f;

#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        load_stage(s, s);
        cp_commit();
    }

    constexpr int NK = K / BK;
    for (int kt = 0; kt < NK; ++kt) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        {
            const int nt = kt + STAGES - 1;
            if (nt < NK) load_stage(nt % STAGES, nt);
            cp_commit();
        }
        const int s = kt % STAGES;
#pragma unroll
        for (int ks = 0; ks < BK / 16; ++ks) {
            uint32_t a[2][4];
            uint32_t br[4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int row = mt * 16 + (lane & 15);
                const int kc = ks * 2 + (lane >> 4);
                const int pc = kc ^ ((row >> 1) & 3);
                ldsm_x4(a[mt], smem_u32(&As[s][row][pc * 8]));
            }
            {
                const int idx = lane >> 3;
                const int k = ks * 16 + (idx & 1) * 8 + (lane & 7);
                const int chunk = warp * 2 + (idx >> 1);
                const int pc = chunk ^ (k & 7);
                ldsm_x4_t(br, smem_u32(&Bs[s][k][pc * 8]));
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 2; ++nt)
                    mma16816(acc[mt][nt], a[mt], br[nt * 2], br[nt * 2 + 1]);
        }
    }

    const int gr = lane >> 2, gc = (lane & 3) * 2;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int row = mt * 16 + gr;
            const int col = bn + warp * 16 + nt * 8 + gc;
            *reinterpret_cast<float2*>(&C[static_cast<size_t>(row) * N + col]) =
                make_float2(acc[mt][nt][0], acc[mt][nt][1]);
            *reinterpret_cast<float2*>(&C[static_cast<size_t>(row + 8) * N + col]) =
                make_float2(acc[mt][nt][2], acc[mt][nt][3]);
        }
}

inline void launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream) {
    using namespace gemm_baseline;
    const dim3 grid(N / BN);
    gemm_kernel<<<grid, THREADS, 0, stream>>>(A, B, C);
}
