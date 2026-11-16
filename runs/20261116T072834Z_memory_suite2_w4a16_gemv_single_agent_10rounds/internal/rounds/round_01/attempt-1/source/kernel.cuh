// W4A16 GEMV: y[r][c] = sum_kk x[r][kk] * ((nibble-8) * scale[c][kk/128]).
// Block = 256 threads (8 warps) covering 32 output columns (4 per warp); k swept in
// 256-wide chunks.  Lane l takes word l of the chunk => weight loads are a fully
// coalesced 128 B per warp instruction and every word is reused for all 4 x rows
// from registers, so the 448 MiB weight matrix is streamed exactly once.
// The x chunk is converted to FP32 once per block into shared memory, so the inner
// loop needs no per-use FP16->FP32 conversion and all 8 warps share it.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;

namespace w4g {

constexpr int KP    = 8;             // kk per lane per chunk (exactly one packed word)
constexpr int KC    = 32 * KP;       // 256 kk per chunk (2 scale groups)
constexpr int NTH   = 256;
constexpr int NW    = NTH / 32;      // 8 warps
constexpr int CW    = 4;             // output columns per warp
constexpr int CTILE = NW * CW;       // 32 output columns per block
constexpr int MROWS = 4;             // x rows handled per block

// Exact conversion of the 4-bit value n to (float)(n - 8): 2^23+n is exact in FP32
// and the subtraction of the neighbouring value 2^23+8 is exact (Sterbenz).
__device__ __forceinline__ float nib_m8(unsigned int n) {
    return __uint_as_float(0x4B000000u | n) - 8388616.0f;
}

__global__ __launch_bounds__(NTH)
void w4a16_gemv_kernel(const __half* __restrict__ x,
                       const unsigned int* __restrict__ qweight,
                       const __half* __restrict__ scales,
                       float* __restrict__ y,
                       int m, int n, int k) {
    extern __shared__ float sx[];                  // MROWS * KC floats

    const int t    = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;

    const int col0   = blockIdx.x * CTILE;
    const int row0   = blockIdx.y * MROWS;
    const int rvalid = m - row0;

    const int wpc = k >> 3;                        // packed words per column
    const int gpc = k >> 7;                        // scale groups per column

    int cols[CW];
    #pragma unroll
    for (int i = 0; i < CW; ++i) cols[i] = col0 + warp * CW + i;

    float acc[CW][MROWS];
    #pragma unroll
    for (int i = 0; i < CW; ++i)
        #pragma unroll
        for (int r = 0; r < MROWS; ++r) acc[i][r] = 0.0f;

    const int lane_kk = lane * KP;

    for (int kk0 = 0; kk0 < k; kk0 += KC) {
        const int kc = (k - kk0 < KC) ? (k - kk0) : KC;

        // ---- stage x chunk into shared memory as FP32 ----
        if (kc == KC && rvalid >= MROWS) {
            constexpr int PER = KC / 8;            // 8-half items per row
            #pragma unroll
            for (int it = 0; it < (MROWS * PER + NTH - 1) / NTH; ++it) {
                const int idx = t + it * NTH;
                if (idx < MROWS * PER) {
                    const int r = idx >> 5;        // PER == 32
                    const int j = (idx & (PER - 1)) * 8;
                    union { uint4 v; __half2 h[4]; } u;
                    u.v = *reinterpret_cast<const uint4*>(
                              x + (std::size_t)(row0 + r) * k + kk0 + j);
                    float* dst = sx + r * KC + j;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float2 f = __half22float2(u.h[q]);
                        dst[2 * q]     = f.x;
                        dst[2 * q + 1] = f.y;
                    }
                }
            }
        } else {
            #pragma unroll
            for (int r = 0; r < MROWS; ++r) {
                float* dst = sx + r * KC;
                if (r < rvalid) {
                    const __half* src = x + (std::size_t)(row0 + r) * k + kk0;
                    for (int j = t; j < kc; j += NTH) dst[j] = __half2float(src[j]);
                    for (int j = kc + t; j < KC; j += NTH) dst[j] = 0.0f;
                } else {
                    for (int j = t; j < KC; j += NTH) dst[j] = 0.0f;
                }
            }
        }
        __syncthreads();

        // ---- this lane's x slice -> registers (conflict-light float4 reads) ----
        __align__(16) float xr[MROWS][KP];
        #pragma unroll
        for (int r = 0; r < MROWS; ++r)
            #pragma unroll
            for (int q = 0; q < KP / 4; ++q)
                *reinterpret_cast<float4*>(&xr[r][q * 4]) =
                    *reinterpret_cast<const float4*>(sx + r * KC + lane_kk + q * 4);

        const bool act = (lane_kk < kc);
        const int wbase = (kk0 >> 3) + (act ? lane : 0);
        const int gbase = (kk0 >> 7) + (act ? (lane >> 4) : 0);

        unsigned int wv[CW];
        float sc[CW];
        #pragma unroll
        for (int i = 0; i < CW; ++i) {
            const int c = cols[i];
            if (c < n) {
                wv[i] = qweight[(std::size_t)c * wpc + wbase];
                sc[i] = __half2float(scales[(std::size_t)c * gpc + gbase]);
            } else {
                wv[i] = 0u;
                sc[i] = 0.0f;
            }
        }

        #pragma unroll
        for (int i = 0; i < CW; ++i) {
            if (cols[i] >= n) continue;
            const unsigned int pk = wv[i];
            float p[MROWS];
            #pragma unroll
            for (int r = 0; r < MROWS; ++r) p[r] = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float w = nib_m8((pk >> (4 * j)) & 15u);
                #pragma unroll
                for (int r = 0; r < MROWS; ++r) p[r] += xr[r][j] * w;
            }
            #pragma unroll
            for (int r = 0; r < MROWS; ++r) acc[i][r] += sc[i] * p[r];
        }
        __syncthreads();
    }

    // ---- lanes hold different k slices: reduce across the warp ----
    #pragma unroll
    for (int i = 0; i < CW; ++i) {
        const int c = cols[i];
        #pragma unroll
        for (int r = 0; r < MROWS; ++r) {
            float v = acc[i][r];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0 && c < n && (row0 + r) < m)
                y[(std::size_t)(row0 + r) * n + c] = v;
        }
    }
}

}  // namespace w4g

inline void launch_w4a16_gemv(const __half* x, const unsigned int* qweight, const __half* scales, float* y, int m,
                              int n, int k, cudaStream_t stream) {
    if (m <= 0 || n <= 0 || k <= 0) return;
    const int gx = (n + w4g::CTILE - 1) / w4g::CTILE;
    const int gy = (m + w4g::MROWS - 1) / w4g::MROWS;
    const dim3 grid(gx, gy);
    const std::size_t shmem = (std::size_t)w4g::MROWS * w4g::KC * sizeof(float);
    w4g::w4a16_gemv_kernel<<<grid, w4g::NTH, shmem, stream>>>(x, qweight, scales, y, m, n, k);
}
