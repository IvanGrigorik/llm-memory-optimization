
// W4A16 GEMM, v6: tensor cores. Weights are dequantized into shared memory as FP16 in an
// [n][k] layout, x is staged as FP16 in an [m][k] layout, and both are fed to
// mma.sync.m16n8k16.row.col.f32.f16.f16.f32 via ldmatrix. Warp tile 32x32 (2 m16 x 4 n8,
// 32 fp32 accumulators); 4 warps per block -> block tile 64x64; BK=32 stages with the
// global loads software-pipelined into registers; split-K=4 with fp32 atomics.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;

constexpr int BN     = 64;
constexpr int BK     = 32;
constexpr int NTHR   = 128;
constexpr int SPLITK = 4;
constexpr int SROW   = 40;   // halves per shared row: BK + 8 padding
constexpr int BPSM   = 6;

__device__ __forceinline__ unsigned w4_smem(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void ldm_x4(unsigned r[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(w4_smem(p)));
}
__device__ __forceinline__ void ldm_x2(unsigned r[2], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(w4_smem(p)));
}
__device__ __forceinline__ void mma16816(float c[4], const unsigned a[4], const unsigned b[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__global__ void w4a16_repack_kernel(const unsigned int* __restrict__ q,
                                    const __half* __restrict__ s,
                                    unsigned int* __restrict__ pw,
                                    __half* __restrict__ ps,
                                    int n, int k) {
    const int nw = k / 8;
    const int ng = k / W4_GROUP;
    const int nt = n * nw;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nt; i += gridDim.x * blockDim.x) {
        const int col = i / nw, w = i - col * nw;
        const int tile = col / BN, lane = col - tile * BN;
        const size_t dst = ((size_t)tile * nw + w) * BN + lane;
        if (dst < (size_t)n * nw) pw[dst] = q[i];
    }
    const int nt2 = n * ng;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < nt2; i += gridDim.x * blockDim.x) {
        const int col = i / ng, g = i - col * ng;
        const int tile = col / BN, lane = col - tile * BN;
        const size_t dst = ((size_t)tile * ng + g) * BN + lane;
        if (dst < (size_t)n * ng) ps[dst] = s[i];
    }
}

__global__ void __launch_bounds__(NTHR, BPSM)
w4a16_gemm_kernel(const __half* __restrict__ x,
                  const unsigned int* __restrict__ packed_w,
                  const __half* __restrict__ packed_s,
                  float* __restrict__ accbuf,
                  int m, int n, int k) {
    __shared__ __half sA[64][SROW];   // [m][k] fp16
    __shared__ __half sB[64][SROW];   // [col][k] fp16, dequantized

    const int tile = blockIdx.x;
    const int sp   = blockIdx.y;
    const int col0 = tile * BN;
    const int nw   = k >> 3;
    const int ng   = k / W4_GROUP;
    const int kper = k / SPLITK;
    const int kb0  = sp * kper;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rbase = (warp >> 1) * 32;   // this warp's 2 m16 tiles
    const int cbase = (warp & 1) * 32;    // this warp's 4 n8 tiles

    const int aRow = (lane & 7) + 8 * ((lane >> 3) & 1);
    const int aK   = 8 * ((lane >> 4) & 1);
    const int bRow = (lane & 7);
    const int bK   = 8 * ((lane >> 3) & 1);

    __half* pa0 = &sA[rbase + aRow][aK];
    __half* pa1 = &sA[rbase + 16 + aRow][aK];
    __half* pb0 = &sB[cbase + bRow][bK];
    __half* pb1 = &sB[cbase + 8 + bRow][bK];
    __half* pb2 = &sB[cbase + 16 + bRow][bK];
    __half* pb3 = &sB[cbase + 24 + bRow][bK];

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.0f;

    const int xrow   = tid & 63;
    const int xchunk = tid >> 6;
    const int wcol   = tid & 63;
    const int wchunk = tid >> 6;
    const bool wok   = (col0 + wcol) < n;
    const int  xr    = xrow < m ? xrow : m - 1;

    const unsigned int* pwp = packed_w + (size_t)tile * nw * BN + (size_t)(kb0 >> 3) * BN
                              + 2 * wchunk * BN + wcol;
    const __half* psp = packed_s + (size_t)tile * ng * BN + (kb0 / W4_GROUP) * BN + wcol;

    uint4 rxa = *reinterpret_cast<const uint4*>(x + (size_t)xr * k + kb0 + 16 * xchunk);
    unsigned int rw0 = pwp[0];
    unsigned int rw1 = pwp[BN];
    float rsc = wok ? __half2float(psp[0]) : 0.0f;

    const int nstage = kper / BK;
    for (int st = 0; st < nstage; ++st) {
        __syncthreads();

        *reinterpret_cast<uint4*>(&sA[xrow][16 * xchunk]) = rxa;

        {
            const __half2 s2 = __half2half2(__float2half_rn(rsc));
            const __half2 b2 = __hmul2(s2, __half2half2(__float2half_rn(-1032.0f)));
            unsigned int o[8];
            #pragma unroll
            for (int wj = 0; wj < 2; ++wj) {
                const unsigned int w = wj ? rw1 : rw0;
                const unsigned int e = w & 0x0F0F0F0Fu;
                const unsigned int d = (w >> 4) & 0x0F0F0F0Fu;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    unsigned int u = __byte_perm(e, d, 0x8480u + 0x0101u * j) | 0x64006400u;
                    __half2 h = *reinterpret_cast<__half2*>(&u);
                    h = __hfma2(h, s2, b2);
                    o[4 * wj + j] = *reinterpret_cast<unsigned int*>(&h);
                }
            }
            uint4 v0 = make_uint4(o[0], o[1], o[2], o[3]);
            uint4 v1 = make_uint4(o[4], o[5], o[6], o[7]);
            *reinterpret_cast<uint4*>(&sB[wcol][16 * wchunk])     = v0;
            *reinterpret_cast<uint4*>(&sB[wcol][16 * wchunk + 8]) = v1;
        }

        __syncthreads();

        if (st + 1 < nstage) {
            pwp += 4 * BN;
            rw0 = pwp[0];
            rw1 = pwp[BN];
            rxa = *reinterpret_cast<const uint4*>(x + (size_t)xr * k + kb0 + (st + 1) * BK + 16 * xchunk);
            if (((st + 1) & 3) == 0) psp += BN;
            rsc = wok ? __half2float(psp[0]) : 0.0f;
        }

        #pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            unsigned int fa0[4], fa1[4], fb0[2], fb1[2], fb2[2], fb3[2];
            ldm_x4(fa0, pa0 + ks);
            ldm_x4(fa1, pa1 + ks);
            ldm_x2(fb0, pb0 + ks);
            ldm_x2(fb1, pb1 + ks);
            ldm_x2(fb2, pb2 + ks);
            ldm_x2(fb3, pb3 + ks);
            mma16816(acc[0][0], fa0, fb0);
            mma16816(acc[0][1], fa0, fb1);
            mma16816(acc[0][2], fa0, fb2);
            mma16816(acc[0][3], fa0, fb3);
            mma16816(acc[1][0], fa1, fb0);
            mma16816(acc[1][1], fa1, fb1);
            mma16816(acc[1][2], fa1, fb2);
            mma16816(acc[1][3], fa1, fb3);
        }
    }

    const int er = rbase + (lane >> 2);
    const int ec = cbase + 2 * (lane & 3);
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int r0 = er + 16 * mt;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c = col0 + ec + 8 * nt;
            if (c < n) {
                if (r0 < m) {
                    atomicAdd(accbuf + (size_t)r0 * n + c, acc[mt][nt][0]);
                    atomicAdd(accbuf + (size_t)r0 * n + c + 1, acc[mt][nt][1]);
                }
                if (r0 + 8 < m) {
                    atomicAdd(accbuf + (size_t)(r0 + 8) * n + c, acc[mt][nt][2]);
                    atomicAdd(accbuf + (size_t)(r0 + 8) * n + c + 1, acc[mt][nt][3]);
                }
            }
        }
    }
}

__global__ void w4a16_cast_kernel(const float* __restrict__ a, __half* __restrict__ y, int total) {
    const int base = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (base + 4 <= total) {
        const float4 v = *reinterpret_cast<const float4*>(a + base);
        *reinterpret_cast<__half2*>(y + base)     = __floats2half2_rn(v.x, v.y);
        *reinterpret_cast<__half2*>(y + base + 2) = __floats2half2_rn(v.z, v.w);
    } else {
        for (int i = base; i < total; ++i) y[i] = __float2half_rn(a[i]);
    }
}

static float* g_acc = nullptr;
static size_t g_acc_cap = 0;

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int nw = k / 8;
    const int total = n * nw;
    const int threads = 256;
    int blocks = (total + threads - 1) / threads;
    if (blocks > 4096) blocks = 4096;
    if (blocks < 1) blocks = 1;
    w4a16_repack_kernel<<<blocks, threads, 0, stream>>>(qweight, scales, packed_w, packed_s, n, k);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const size_t need = (size_t)m * n * sizeof(float);
    if (need > g_acc_cap) {
        if (g_acc) cudaFree(g_acc);
        cudaMalloc(&g_acc, need);
        g_acc_cap = need;
    }
    cudaMemsetAsync(g_acc, 0, need, stream);
    const dim3 grid((n + BN - 1) / BN, SPLITK);
    w4a16_gemm_kernel<<<grid, NTHR, 0, stream>>>(x, packed_w, packed_s, g_acc, m, n, k);
    const int total = m * n;
    const int threads = 256;
    const int blocks = (total + threads * 4 - 1) / (threads * 4);
    w4a16_cast_kernel<<<blocks, threads, 0, stream>>>(g_acc, y, total);
}
