
// W4A16 GEMM, v13: tensor cores with EXACT weights. The nibble values (nibble-8) are small
// integers, hence exact in FP16, so they are fed to mma.sync.m16n8k16 as-is; the FP16 scale
// (constant over each 128-wide k group) is applied to the FP32 accumulator once per group
// (T += scale * C, then C is zeroed). This avoids the FP16 rounding of dequantized weights
// that cost accuracy in the previous attempt.
// Block tile 64x64 (8 warps, warp tile 16x32 = 1 m16 x 4 n8 = 16 fp32 accumulators x2 for
// the per-group flush), BK=32 stages, pipelined global prefetch, split-K=4 with fp32
// atomics into a scratch buffer, then a vectorized FP16 cast.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;

constexpr int BN     = 64;
constexpr int BK     = 32;
constexpr int NTHR   = 256;
constexpr int SPLITK = 4;
constexpr int SROW   = 40;   // halves per shared row (BK + 8 pad, keeps 16B alignment)
constexpr int BPSM   = 4;

__device__ __forceinline__ unsigned w4_smem(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void ldm_x4(unsigned r[4], const void* p) {
    const unsigned a = w4_smem(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldm_x2(unsigned& r0, unsigned& r1, const void* p) {
    const unsigned a = w4_smem(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"(a));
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
    __shared__ __align__(16) __half sA[64][SROW];   // [m][k] fp16
    __shared__ __align__(16) __half sB[64][SROW];   // [col][k] integer weights, fp16 exact
    __shared__ __half sS[64];                       // scale of the current 128-wide group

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
    const int rbase = (warp & 3) * 16;    // warp tile: 16 rows
    const int cbase = (warp >> 2) * 32;   //             32 cols
    const int lr = lane >> 2;             // row within an 8-row fragment group
    const int lc = 2 * (lane & 3);        // column pair within an 8-column group

    float C[4][4];
    float T[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt)
        #pragma unroll
        for (int q = 0; q < 4; ++q) { C[nt][q] = 0.0f; T[nt][q] = 0.0f; }

    const int xrow   = tid & 63;
    const int xchunk = tid >> 6;          // 0..3, 8 halves each
    const int wcol   = tid & 63;
    const int wchunk = tid >> 6;          // 0..3, one packed word each
    const int  xr    = xrow < m ? xrow : m - 1;
    const int  wsrc  = (col0 + wcol < n) ? wcol : (n - 1 - col0);

    const unsigned int* pwp = packed_w + (size_t)tile * nw * BN + (size_t)(kb0 >> 3) * BN
                              + wchunk * BN + wsrc;
    const __half* psp = packed_s + (size_t)tile * ng * BN + (kb0 / W4_GROUP) * BN + wsrc;

    uint4    rxa = *reinterpret_cast<const uint4*>(x + (size_t)xr * k + kb0 + 8 * xchunk);
    unsigned int rw = pwp[0];
    float rsc = (tid < 64) ? __half2float(psp[0]) : 0.0f;

    const int nstage = kper / BK;         // 32 for split-K=4
    const int ngroup = kper / W4_GROUP;   // 8
    for (int g = 0; g < ngroup; ++g) {
        for (int sub = 0; sub < W4_GROUP / BK; ++sub) {
            const int st = g * (W4_GROUP / BK) + sub;
            __syncthreads();

            *reinterpret_cast<uint4*>(&sA[xrow][8 * xchunk]) = rxa;
            {
                unsigned int o[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int va = (int)((rw >> (8 * j)) & 15u) - 8;
                    const int vb = (int)((rw >> (8 * j + 4)) & 15u) - 8;
                    __half2 h = __floats2half2_rn((float)va, (float)vb);
                    o[j] = *reinterpret_cast<unsigned int*>(&h);
                }
                *reinterpret_cast<uint4*>(&sB[wcol][8 * wchunk]) = make_uint4(o[0], o[1], o[2], o[3]);
            }
            if (sub == 0 && tid < 64) sS[tid] = __float2half_rn(rsc);

            __syncthreads();

            if (st + 1 < nstage) {
                pwp += 4 * BN;
                rw = pwp[0];
                rxa = *reinterpret_cast<const uint4*>(x + (size_t)xr * k + kb0 + (st + 1) * BK + 8 * xchunk);
                if (sub == W4_GROUP / BK - 1) {
                    psp += BN;
                    rsc = (tid < 64) ? __half2float(psp[0]) : 0.0f;
                }
            }

            #pragma unroll
            for (int ks = 0; ks < BK; ks += 16) {
                // one ldmatrix.x4 for the 16x16 A fragment, one ldmatrix.x2 per n8 tile
                unsigned int af[4];
                ldm_x4(af, &sA[rbase + (lane & 15)][ks + 8 * (lane >> 4)]);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    unsigned int bf0, bf1;
                    ldm_x2(bf0, bf1, &sB[cbase + 8 * nt + (lane & 7)][ks + 8 * ((lane >> 3) & 1)]);
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+f"(C[nt][0]), "+f"(C[nt][1]), "+f"(C[nt][2]), "+f"(C[nt][3])
                                 : "r"(af[0]), "r"(af[1]), "r"(af[2]), "r"(af[3]), "r"(bf0), "r"(bf1));
                }
            }
        }

        // end of a 128-wide k group: fold the group scale into the total accumulator
        float sf[4][2];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            #pragma unroll
            for (int q = 0; q < 2; ++q)
                sf[nt][q] = __half2float(sS[cbase + 8 * nt + lc + q]);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt)
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                T[nt][q] = fmaf(sf[nt][q & 1], C[nt][q], T[nt][q]);
                C[nt][q] = 0.0f;
            }
    }

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int c = col0 + cbase + 8 * nt + lc;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int row = rbase + lr + (q >> 1) * 8;
            const int cc  = c + (q & 1);
            if (cc < n && row < m) atomicAdd(accbuf + (size_t)row * n + cc, T[nt][q]);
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
