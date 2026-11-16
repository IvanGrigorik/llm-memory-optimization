// W4A16 GEMV: coalesced 4-bit weight streaming; x staged in shared memory as float.
// Round 6: 2048-k tile, 256 threads, and each lane takes TWO 32-k chunks per column (words 4*lane and
// 128+4*lane) so a warp issues 1 KB of adjacent weight bytes per column per tile -> full DRAM rows.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;

namespace {

constexpr int W4_THREADS = 256;                     // 8 warps
constexpr int W4_CPB     = 32;                      // 8 warps * 4 columns
constexpr int W4_TILE    = 2048;                    // k values per shared tile
constexpr int W4_PAD     = W4_TILE + W4_TILE / 8;   // 4 pad floats per 32 k
constexpr int W4_CHOFF   = 1152;                    // shared offset of the 2nd 1024-k chunk
constexpr unsigned int W4_MG = 0x4B000000u;         // 2^23 as float bits

#define W4_H2F2(u) __half22float2(__halves2half2(__ushort_as_half((unsigned short)((u) & 0xFFFFu)), \
                                                 __ushort_as_half((unsigned short)((u) >> 16))))
#define W4_NIB(src, sel, s) ((__uint_as_float(__byte_perm((src), W4_MG, (sel))) - 8388616.0f) * (s))

template <int M>
__device__ __forceinline__ void w4_gemv_impl(const __half* __restrict__ x,
                                             const unsigned int* __restrict__ qweight,
                                             const __half* __restrict__ scales,
                                             float* __restrict__ y,
                                             int n, int k, int col0, float* sx) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int  c[4];
    bool ok[4];
    bool all_ok = true;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int cc = col0 + warp * 4 + j;
        ok[j] = (cc < n);
        all_ok &= ok[j];
        c[j]  = ok[j] ? cc : (n - 1);
    }
    const bool vec_store = all_ok && ((n & 3) == 0) && ((c[0] & 3) == 0);

    float acc[4][M];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        #pragma unroll
        for (int r = 0; r < M; ++r) acc[j][r] = 0.0f;

    const int nw = k >> 3;
    const int ng = k >> 7;

    for (int k0 = 0; k0 < k; k0 += W4_TILE) {
        const int klA = k0 + 32 * lane;
        const int klB = k0 + 1024 + 32 * lane;
        const bool kinA = (klA < k);
        const bool kinB = (klB < k);

        // ---- 1) weight loads first: two uint4 per column, addresses 512B apart -> 1KB runs ----
        unsigned int wv[4][8];
        float scA[4], scB[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (kinA) {
                const std::size_t base = (std::size_t)c[j] * nw + (k0 >> 3) + 4 * lane;
                const uint4 t = *reinterpret_cast<const uint4*>(qweight + base);
                wv[j][0] = t.x; wv[j][1] = t.y; wv[j][2] = t.z; wv[j][3] = t.w;
                scA[j] = __half2float(scales[(std::size_t)c[j] * ng + (klA >> 7)]);
            } else {
                wv[j][0] = wv[j][1] = wv[j][2] = wv[j][3] = 0u;
                scA[j] = 0.0f;
            }
            if (kinB) {
                const std::size_t base = (std::size_t)c[j] * nw + ((k0 + 1024) >> 3) + 4 * lane;
                const uint4 t = *reinterpret_cast<const uint4*>(qweight + base);
                wv[j][4] = t.x; wv[j][5] = t.y; wv[j][6] = t.z; wv[j][7] = t.w;
                scB[j] = __half2float(scales[(std::size_t)c[j] * ng + (klB >> 7)]);
            } else {
                wv[j][4] = wv[j][5] = wv[j][6] = wv[j][7] = 0u;
                scB[j] = 0.0f;
            }
        }

        // ---- 2) stage 2048 k of x into shared as float (thread t owns k = k0+8t .. +7) ----
        const int kk = k0 + 8 * tid;
        #pragma unroll
        for (int r = 0; r < M; ++r) {
            float4 v0, v1;
            if (kk < k) {
                const uint4 t = *reinterpret_cast<const uint4*>(x + (std::size_t)r * k + kk);
                const float2 a0 = W4_H2F2(t.x);
                const float2 a1 = W4_H2F2(t.y);
                const float2 a2 = W4_H2F2(t.z);
                const float2 a3 = W4_H2F2(t.w);
                v0 = make_float4(a0.x, a0.y, a1.x, a1.y);
                v1 = make_float4(a2.x, a2.y, a3.x, a3.y);
            } else {
                v0 = make_float4(0.f, 0.f, 0.f, 0.f);
                v1 = make_float4(0.f, 0.f, 0.f, 0.f);
            }
            float* dst = sx + r * W4_PAD + 8 * tid + 4 * (tid >> 2);
            *reinterpret_cast<float4*>(dst)     = v0;
            *reinterpret_cast<float4*>(dst + 4) = v1;
        }
        __syncthreads();

        // ---- 3) compute: 8 sub-steps, chunk A (sub<4) then chunk B ----
        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const int ch   = sub >> 2;
            const int s8   = sub & 3;
            const int kbase = k0 + ch * 1024 + 32 * lane + 8 * s8;
            if (kbase < k) {
                float xa[M][8];
                #pragma unroll
                for (int r = 0; r < M; ++r) {
                    const float* p = sx + r * W4_PAD + ch * W4_CHOFF + 36 * lane + 8 * s8;
                    const float4 a = *reinterpret_cast<const float4*>(p);
                    const float4 b = *reinterpret_cast<const float4*>(p + 4);
                    xa[r][0] = a.x; xa[r][1] = a.y; xa[r][2] = a.z; xa[r][3] = a.w;
                    xa[r][4] = b.x; xa[r][5] = b.y; xa[r][6] = b.z; xa[r][7] = b.w;
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float s = ch ? scB[j] : scA[j];
                    const unsigned int w  = wv[j][sub];
                    const unsigned int lo = w & 0x0F0F0F0Fu;
                    const unsigned int hi = (w >> 4) & 0x0F0F0F0Fu;
                    float f[8];
                    f[0] = W4_NIB(lo, 0x7440u, s); f[1] = W4_NIB(hi, 0x7440u, s);
                    f[2] = W4_NIB(lo, 0x7441u, s); f[3] = W4_NIB(hi, 0x7441u, s);
                    f[4] = W4_NIB(lo, 0x7442u, s); f[5] = W4_NIB(hi, 0x7442u, s);
                    f[6] = W4_NIB(lo, 0x7443u, s); f[7] = W4_NIB(hi, 0x7443u, s);
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        #pragma unroll
                        for (int r = 0; r < M; ++r)
                            acc[j][r] = fmaf(xa[r][t], f[t], acc[j][r]);
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int r = 0; r < M; ++r) {
            float v = acc[j][r];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_down_sync(0xffffffffu, v, off);
            acc[j][r] = v;
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < M; ++r) {
            if (vec_store) {
                const float4 v = make_float4(acc[0][r], acc[1][r], acc[2][r], acc[3][r]);
                *reinterpret_cast<float4*>(y + (std::size_t)r * n + c[0]) = v;
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (ok[j]) y[(std::size_t)r * n + c[j]] = acc[j][r];
            }
        }
    }
}

// Generic path for m > 4: one warp per column, coalesced word loads, rows unrolled with predication.
__global__ void w4a16_gemv_kernel_tall(const __half* __restrict__ x, const unsigned int* __restrict__ qweight,
                                       const __half* __restrict__ scales, float* __restrict__ y,
                                       int m, int n, int k) {
    const int lane = threadIdx.x & 31;
    const int col  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (col >= n) return;
    const unsigned int* w = qweight + (std::size_t)col * (k >> 3);
    const __half*       s = scales  + (std::size_t)col * (k >> 7);
    float acc[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) acc[r] = 0.0f;
    const int nwords = k >> 3;
    for (int word = lane; word < nwords; word += 32) {
        const unsigned int lo = w[word] & 0x0F0F0F0Fu;
        const unsigned int hi = (w[word] >> 4) & 0x0F0F0F0Fu;
        const float scl = __half2float(s[word >> 4]);
        float f[8];
        f[0] = W4_NIB(lo, 0x7440u, scl); f[1] = W4_NIB(hi, 0x7440u, scl);
        f[2] = W4_NIB(lo, 0x7441u, scl); f[3] = W4_NIB(hi, 0x7441u, scl);
        f[4] = W4_NIB(lo, 0x7442u, scl); f[5] = W4_NIB(hi, 0x7442u, scl);
        f[6] = W4_NIB(lo, 0x7443u, scl); f[7] = W4_NIB(hi, 0x7443u, scl);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            const int kk = word * 8 + t;
            #pragma unroll
            for (int r = 0; r < 16; ++r)
                if (r < m) acc[r] = fmaf(__half2float(x[(std::size_t)r * k + kk]), f[t], acc[r]);
        }
    }
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        if (r < m) {
            float v = acc[r];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) y[(std::size_t)r * n + col] = v;
        }
    }
}

}  // namespace

__global__ void __launch_bounds__(W4_THREADS, 2)
w4a16_gemv_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ qweight,
                  const __half* __restrict__ scales, float* __restrict__ y,
                  int m, int n, int k) {
    __shared__ float sx[4 * W4_PAD];
    const int col0 = blockIdx.x * W4_CPB;
    if (m == 4)      w4_gemv_impl<4>(x, qweight, scales, y, n, k, col0, sx);
    else if (m == 3) w4_gemv_impl<3>(x, qweight, scales, y, n, k, col0, sx);
    else if (m == 2) w4_gemv_impl<2>(x, qweight, scales, y, n, k, col0, sx);
    else             w4_gemv_impl<1>(x, qweight, scales, y, n, k, col0, sx);
}

inline void launch_w4a16_gemv(const __half* x, const unsigned int* qweight, const __half* scales, float* y, int m,
                              int n, int k, cudaStream_t stream) {
    if (n <= 0) return;
    if (m >= 1 && m <= 4) {
        const dim3 grid((n + W4_CPB - 1) / W4_CPB);
        w4a16_gemv_kernel<<<grid, W4_THREADS, 0, stream>>>(x, qweight, scales, y, m, n, k);
    } else {
        const int warps = 8;
        const dim3 grid((n + warps - 1) / warps);
        w4a16_gemv_kernel_tall<<<grid, warps * 32, 0, stream>>>(x, qweight, scales, y, m, n, k);
    }
}
