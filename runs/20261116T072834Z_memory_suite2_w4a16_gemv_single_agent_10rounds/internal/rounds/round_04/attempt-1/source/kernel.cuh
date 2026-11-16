// W4A16 GEMV: y[r][c] = sum_kk x[r][kk] * ((nibble-8) * scale[c][kk/128]).
// Block = 256 threads / 8 warps covering 32 output columns (4 per warp).  Lane l of a
// warp takes word l of the sub-chunk, so weight loads are one fully coalesced 128 B
// instruction and each word feeds all 4 x rows from registers => weights streamed once.
// This version halves the live x registers: the nibble loop is split into two halves of
// four (nibbles 0-3 then 4-7), so only xr[4][4] = 16 registers are live instead of 32 and
// each nibble is still extracted exactly once.  That should bring the kernel to 64
// registers and 4 blocks/SM (32 warps) to cover the long-scoreboard and barrier stalls.
// Shared x staging is swizzled (conflict-free) and the group scale is folded into the
// weight, (n-8)*scale, which is exact.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;

namespace w4g {

constexpr int KP    = 8;               // kk per lane per sub-chunk = one packed word
constexpr int SUBC  = 32 * KP;         // 256 kk (256 floats) per sub-chunk
constexpr int NSUB  = 4;               // sub-chunks per staged chunk
constexpr int KC    = NSUB * SUBC;     // 1024 kk staged per chunk
constexpr int NTH   = 256;
constexpr int NW    = NTH / 32;        // 8 warps
constexpr int CW    = 4;               // columns per warp
constexpr int CTILE = NW * CW;         // 32 columns per block
constexpr int MROWS = 4;               // x rows per block
constexpr int LP    = KC / 8;          // 8-half load items per row
constexpr int IPT   = MROWS * LP / NTH;// load items per thread
constexpr int RST   = NTH / LP;        // row stride between a thread's items
constexpr int BUF   = MROWS * KC;      // floats of shared staging

// Exact (float)(n - 8) for a 4-bit n: 2^23+n is exact and the subtraction of the
// neighbouring value 2^23+8 is exact (Sterbenz).
__device__ __forceinline__ float nib_m8(unsigned int n) {
    return __uint_as_float(0x4B000000u | n) - 8388616.0f;
}

__global__ __launch_bounds__(NTH, 4)
void w4a16_gemv_kernel(const __half* __restrict__ x,
                       const unsigned int* __restrict__ qweight,
                       const __half* __restrict__ scales,
                       float* __restrict__ y,
                       int m, int n, int k) {
    extern __shared__ float sx[];              // BUF floats

    const int t    = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;

    const int col0   = blockIdx.x * CTILE;
    const int row0   = blockIdx.y * MROWS;
    const int rvalid = m - row0;

    const int wpc = k >> 3;
    const int gpc = k >> 7;

    const unsigned int colw[CW];
    const unsigned int colg[CW];
    int cols[CW];
    #pragma unroll
    for (int i = 0; i < CW; ++i) {
        const int c = col0 + warp * CW + i;
        cols[i] = c;
        colw[i] = (unsigned int)c * (unsigned int)wpc;
        colg[i] = (unsigned int)c * (unsigned int)gpc;
    }

    float acc[CW][MROWS];
    #pragma unroll
    for (int i = 0; i < CW; ++i)
        #pragma unroll
        for (int r = 0; r < MROWS; ++r) acc[i][r] = 0.0f;

    // staging slot: row r0 + q*RST, 8-half block l0 (sub-chunk l0/32, lane l0%32)
    const int r0 = t / LP;
    const int l0 = t - r0 * LP;
    const int ls = l0 >> 5;
    const int ln = l0 & 31;

    const int nch = (k + KC - 1) / KC;

    for (int ci = 0; ci < nch; ++ci) {
        const int kk0 = ci * KC;
        const int kc  = (k - kk0 < KC) ? (k - kk0) : KC;
        __syncthreads();

        uint4 raw[IPT];
        #pragma unroll
        for (int q = 0; q < IPT; ++q) {
            const int rr = r0 + q * RST;
            const bool ok = (rr < rvalid) && (8 * l0 < kc);
            raw[q] = ok ? *reinterpret_cast<const uint4*>(
                              x + (std::size_t)(row0 + rr) * k + kk0 + 8 * l0)
                        : make_uint4(0u, 0u, 0u, 0u);
        }
        #pragma unroll
        for (int q = 0; q < IPT; ++q) {
            union { uint4 v; __half2 h[4]; } u;
            u.v = raw[q];
            float f[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 v = __half22float2(u.h[j]);
                f[2 * j]     = v.x;
                f[2 * j + 1] = v.y;
            }
            float* dst = sx + (r0 + q * RST) * KC + ls * SUBC;
            *reinterpret_cast<float4*>(dst + 4 * ln)       = make_float4(f[0], f[1], f[2], f[3]);
            *reinterpret_cast<float4*>(dst + 128 + 4 * ln) = make_float4(f[4], f[5], f[6], f[7]);
        }
        __syncthreads();

        #pragma unroll
        for (int s = 0; s < NSUB; ++s) {
            const int kks = kk0 + s * SUBC;
            if (kks >= k) continue;
            const int  kcs = (k - kks < SUBC) ? (k - kks) : SUBC;
            const bool act = (lane * KP < kcs);

            const int widx = (kks >> 3) + (act ? lane : 0);
            const int gidx = (kks >> 7) + (act ? (lane >> 4) : 0);

            unsigned int wv[CW];
            float sc[CW];
            #pragma unroll
            for (int i = 0; i < CW; ++i) {
                if (cols[i] < n) {
                    wv[i] = qweight[colw[i] + (unsigned)widx];
                    sc[i] = __half2float(scales[colg[i] + (unsigned)gidx]);
                } else {
                    wv[i] = 0u;
                    sc[i] = 0.0f;
                }
            }

            __align__(16) float xr[MROWS][4];
            const float* p = sx + s * SUBC + 4 * lane;

            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                #pragma unroll
                for (int r = 0; r < MROWS; ++r)
                    *reinterpret_cast<float4*>(&xr[r][0]) =
                        *reinterpret_cast<const float4*>(p + r * KC + h * 128);
                #pragma unroll
                for (int i = 0; i < CW; ++i) {
                    if (cols[i] >= n) continue;
                    const unsigned int pk  = wv[i];
                    const float        scl = sc[i];
                    #pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        const int j = 4 * h + jj;
                        const float w = nib_m8((pk >> (4 * j)) & 15u) * scl;
                        #pragma unroll
                        for (int r = 0; r < MROWS; ++r) acc[i][r] += xr[r][jj] * w;
                    }
                }
            }
        }
    }

    // lanes own different k slices -> reduce across the warp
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
    static bool s_init = false;
    if (!s_init) {
        cudaFuncSetAttribute((const void*)w4g::w4a16_gemv_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             (int)cudaSharedmemCarveoutMaxShared);
        s_init = true;
    }
    const int gx = (n + w4g::CTILE - 1) / w4g::CTILE;
    const int gy = (m + w4g::MROWS - 1) / w4g::MROWS;
    const dim3 grid(gx, gy);
    const std::size_t shmem = (std::size_t)w4g::BUF * sizeof(float);
    w4g::w4a16_gemv_kernel<<<grid, w4g::NTH, shmem, stream>>>(x, qweight, scales, y, m, n, k);
}
