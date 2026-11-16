// W4A16 GEMV: y[r][c] = sum_kk x[r][kk] * ((nibble-8) * scale[c][kk/128]).
// Lane l of a warp takes word l of the sub-chunk, so weight loads are one fully
// coalesced 128 B instruction and each word feeds all 4 x rows from registers => the
// 448 MiB weight matrix is streamed exactly once (DRAM read == footprint).
// Tuning history: live column streams (= warps/SM x columns/warp) and x re-read volume
// both matter.  Round 7 halved streams but doubled x re-reads and lost.  This version
// keeps the stream count of the best round (16 warps x 4 columns = 64 per SM) while
// halving x re-reads: 512 threads / 16 warps per block and CTILE = 64.  One 96 KB block
// per SM also lets the staging buffer be double buffered, so there is a single
// __syncthreads per 3072-kk chunk and the next chunk's x load is issued before the
// current chunk's compute.
// x is staged as fp32 in a swizzled, bank-conflict-free layout; the group scale is
// folded into the weight ((n-8)*scale, exact); weights are read with __ldcs.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;

namespace w4g {

constexpr int KP    = 8;               // kk per lane per sub-chunk = one packed word
constexpr int SUBC  = 32 * KP;         // 256 kk (256 floats) per sub-chunk
constexpr int NSUB  = 12;              // sub-chunks per staged chunk
constexpr int KC    = NSUB * SUBC;     // 3072 kk staged per chunk
constexpr int NTH   = 512;
constexpr int NW    = NTH / 32;        // 16 warps
constexpr int CW    = 4;               // columns per warp
constexpr int CTILE = NW * CW;         // 64 columns per block
constexpr int MROWS = 4;               // x rows per block
constexpr int LP    = KC / 8;          // 8-half load items per row
constexpr int IPT   = (MROWS * LP + NTH - 1) / NTH;
constexpr int BUF   = MROWS * KC;      // floats per staging buffer

// Exact (float)(n - 8) for a 4-bit n: 2^23+n is exact and the subtraction of the
// neighbouring value 2^23+8 is exact (Sterbenz).
__device__ __forceinline__ float nib_m8(unsigned int n) {
    return __uint_as_float(0x4B000000u | n) - 8388616.0f;
}

// word/group offsets for a sub-chunk starting at kks; lanes whose kk slot falls past the
// end of the k range clamp to lane 0 (their x values are staged as zero).
__device__ __forceinline__ void lane_off(int kks, int k, int lane, unsigned int& wb, unsigned int& gb) {
    const int kcs = (k - kks < SUBC) ? (k - kks) : SUBC;
    const int act = (lane * KP < kcs) ? lane : 0;
    wb = (unsigned int)(kks >> 3) + (unsigned int)act;
    gb = (unsigned int)(kks >> 7) + (unsigned int)(act >> 4);
}

__global__ __launch_bounds__(NTH, 1)
void w4a16_gemv_kernel(const __half* __restrict__ x,
                       const unsigned int* __restrict__ qweight,
                       const __half* __restrict__ scales,
                       float* __restrict__ y,
                       int m, int n, int k) {
    extern __shared__ float sx[];              // 2 * BUF floats

    const int t    = threadIdx.x;
    const int warp = t >> 5;
    const int lane = t & 31;

    const int col0   = blockIdx.x * CTILE;
    const int row0   = blockIdx.y * MROWS;
    const int rvalid = m - row0;

    const int wpc = k >> 3;
    const int gpc = k >> 7;

    unsigned int colw[CW];
    unsigned int colg[CW];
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

    const int nch = (k + KC - 1) / KC;

    // prologue: chunk 0 into buffer 0
    uint4 raw[IPT];
    #pragma unroll
    for (int q = 0; q < IPT; ++q) {
        const int idx = t + q * NTH;
        const int rr  = idx / LP;
        const int ll  = idx - rr * LP;
        const int kc0 = (k < KC) ? k : KC;
        const bool ok = (rr < rvalid) && (8 * ll < kc0);
        raw[q] = ok ? *reinterpret_cast<const uint4*>(
                          x + (std::size_t)(row0 + rr) * k + 8 * ll)
                    : make_uint4(0u, 0u, 0u, 0u);
    }
    #pragma unroll
    for (int q = 0; q < IPT; ++q) {
        const int idx = t + q * NTH;
        const int rr  = idx / LP;
        const int ll  = idx - rr * LP;
        const int ls  = ll >> 5;
        const int ln  = ll & 31;
        union { uint4 v; __half2 h[4]; } u;
        u.v = raw[q];
        float f[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 v = __half22float2(u.h[j]);
            f[2 * j]     = v.x;
            f[2 * j + 1] = v.y;
        }
        float* dst = sx + rr * KC + ls * SUBC;
        *reinterpret_cast<float4*>(dst + 4 * ln)       = make_float4(f[0], f[1], f[2], f[3]);
        *reinterpret_cast<float4*>(dst + 128 + 4 * ln) = make_float4(f[4], f[5], f[6], f[7]);
    }

    for (int ci = 0; ci < nch; ++ci) {
        const int kk0 = ci * KC;
        __syncthreads();                       // buffer (ci&1) fully written

        if (ci + 1 < nch) {                    // issue next chunk's x load now
            const int kk1 = kk0 + KC;
            const int kc1 = (k - kk1 < KC) ? (k - kk1) : KC;
            #pragma unroll
            for (int q = 0; q < IPT; ++q) {
                const int idx = t + q * NTH;
                const int rr  = idx / LP;
                const int ll  = idx - rr * LP;
                const bool ok = (rr < rvalid) && (8 * ll < kc1);
                raw[q] = ok ? *reinterpret_cast<const uint4*>(
                                  x + (std::size_t)(row0 + rr) * k + kk1 + 8 * ll)
                            : make_uint4(0u, 0u, 0u, 0u);
            }
        }

        const float* buf = sx + (ci & 1) * BUF;

        // prime the one-deep weight pipeline with sub-chunk 0
        unsigned int wv[CW], wvN[CW];
        float sc[CW], scN[CW];
        {
            unsigned int wb, gb;
            lane_off(kk0, k, lane, wb, gb);
            #pragma unroll
            for (int i = 0; i < CW; ++i) {
                if (cols[i] < n) {
                    wv[i] = __ldcs(&qweight[colw[i] + wb]);
                    sc[i] = __half2float(scales[colg[i] + gb]);
                } else { wv[i] = 0u; sc[i] = 0.0f; }
            }
        }

        #pragma unroll
        for (int s = 0; s < NSUB; ++s) {
            const int kks = kk0 + s * SUBC;
            if (kks >= k) continue;

            const int kkn = kks + SUBC;        // prefetch the next sub-chunk
            if (s + 1 < NSUB && kkn < k) {
                unsigned int wb, gb;
                lane_off(kkn, k, lane, wb, gb);
                #pragma unroll
                for (int i = 0; i < CW; ++i) {
                    if (cols[i] < n) {
                        wvN[i] = __ldcs(&qweight[colw[i] + wb]);
                        scN[i] = __half2float(scales[colg[i] + gb]);
                    } else { wvN[i] = 0u; scN[i] = 0.0f; }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < CW; ++i) { wvN[i] = 0u; scN[i] = 0.0f; }
            }

            __align__(16) float xr[MROWS][4];
            const float* p = buf + s * SUBC + 4 * lane;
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
                        const float w = nib_m8((pk >> (4 * (4 * h + jj))) & 15u) * scl;
                        #pragma unroll
                        for (int r = 0; r < MROWS; ++r) acc[i][r] += xr[r][jj] * w;
                    }
                }
            }

            if (s + 1 < NSUB) {
                #pragma unroll
                for (int i = 0; i < CW; ++i) { wv[i] = wvN[i]; sc[i] = scN[i]; }
            }
        }

        if (ci + 1 < nch) {                    // convert + store next chunk's x
            #pragma unroll
            for (int q = 0; q < IPT; ++q) {
                const int idx = t + q * NTH;
                const int rr  = idx / LP;
                const int ll  = idx - rr * LP;
                const int ls  = ll >> 5;
                const int ln  = ll & 31;
                union { uint4 v; __half2 h[4]; } u;
                u.v = raw[q];
                float f[8];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 v = __half22float2(u.h[j]);
                    f[2 * j]     = v.x;
                    f[2 * j + 1] = v.y;
                }
                float* dst = sx + ((ci + 1) & 1) * BUF + rr * KC + ls * SUBC;
                *reinterpret_cast<float4*>(dst + 4 * ln)       = make_float4(f[0], f[1], f[2], f[3]);
                *reinterpret_cast<float4*>(dst + 128 + 4 * ln) = make_float4(f[4], f[5], f[6], f[7]);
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
    const std::size_t shmem = (std::size_t)2 * w4g::BUF * sizeof(float);
    w4g::w4a16_gemv_kernel<<<grid, w4g::NTH, shmem, stream>>>(x, qweight, scales, y, m, n, k);
}
