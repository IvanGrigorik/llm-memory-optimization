// W4A16 GEMV: y[r][c] = sum_kk x[r][kk] * ((nibble-8) * scale[c][kk/128]).
// Lane l of a warp takes word l of a sub-chunk, so weight loads are fully coalesced and
// each word feeds all 4 x rows from registers => the 448 MiB weight matrix is streamed
// exactly once (DRAM read == footprint, 484.6 MB).
// Widening the per-lane weight fetch was the biggest remaining lever (128 B -> 256 B
// requests gave 18.1x -> 18.9x), so this version takes the last step: a lane owns 32
// consecutive kk of a sub-chunk and fetches them with one uint4, i.e. 512 B / 16 sectors
// per warp instruction, the fully vectorised width.  Weight and scale requests both drop
// to 0.92M (from 3.67M originally) and total global load requests to ~2.4M.  The x
// register file is unchanged: the 32 kk are consumed as eight quarters of four, so only
// xr[4][4] = 16 registers are live.
// x is staged as fp32 in a swizzled, bank-conflict-free layout (a lane's quarter q sits
// at q*128 + 4*lane); the group scale is folded into the weight, (n-8)*scale, which is
// exact.  Two 256-thread blocks per SM, 3072-kk staged chunk (1536 B run per column).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;

namespace w4g {

constexpr int KP    = 32;              // kk per lane per sub-chunk (four packed words)
constexpr int SUBC  = 32 * KP;         // 1024 kk (1024 floats) per sub-chunk
constexpr int NSUB  = 3;               // sub-chunks per staged chunk
constexpr int KC    = NSUB * SUBC;     // 3072 kk staged per chunk
constexpr int NTH   = 256;
constexpr int NW    = NTH / 32;        // 8 warps
constexpr int CW    = 4;               // columns per warp
constexpr int CTILE = NW * CW;         // 32 columns per block
constexpr int MROWS = 4;               // x rows per block
constexpr int LP    = KC / 8;          // 8-half load items per row
constexpr int IPT   = (MROWS * LP + NTH - 1) / NTH;
constexpr int BUF   = MROWS * KC;      // floats of shared staging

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
    wb = (unsigned int)(kks >> 3) + (unsigned int)(4 * act);
    gb = (unsigned int)(kks >> 7) + (unsigned int)(act >> 2);
}

__global__ __launch_bounds__(NTH, 2)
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

    // staging slot: row r0 + q, 8-half item ll -> (sub-chunk ll/128, lane ll/4, third ll&3)
    int s_r[IPT], s_l[IPT];
    #pragma unroll
    for (int q = 0; q < IPT; ++q) {
        const int idx = t + q * NTH;
        s_r[q] = idx / LP;
        s_l[q] = idx - s_r[q] * LP;
    }

    const int nch = (k + KC - 1) / KC;

    for (int ci = 0; ci < nch; ++ci) {
        const int kk0 = ci * KC;
        const int kc  = (k - kk0 < KC) ? (k - kk0) : KC;
        __syncthreads();

        // ---- stage the x chunk as fp32 into the swizzled shared layout ----
        #pragma unroll
        for (int q = 0; q < IPT; ++q) {
            const int rr = s_r[q];
            const int ll = s_l[q];
            const bool ok = (rr < rvalid) && (8 * ll < kc);
            uint4 raw = ok ? *reinterpret_cast<const uint4*>(
                                 x + (std::size_t)(row0 + rr) * k + kk0 + 8 * ll)
                           : make_uint4(0u, 0u, 0u, 0u);
            union { uint4 v; __half2 h[4]; } u;
            u.v = raw;
            float f[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 v = __half22float2(u.h[j]);
                f[2 * j]     = v.x;
                f[2 * j + 1] = v.y;
            }
            const int ls = ll >> 7;                 // sub-chunk (128 items each)
            const int jj = ll & 127;
            const int ln = jj >> 2;                 // lane
            const int hh = jj & 3;                  // which quarter-pair of that lane
            float* dst = sx + rr * KC + ls * SUBC + hh * 256 + 4 * ln;
            *reinterpret_cast<float4*>(dst)       = make_float4(f[0], f[1], f[2], f[3]);
            *reinterpret_cast<float4*>(dst + 128) = make_float4(f[4], f[5], f[6], f[7]);
        }
        __syncthreads();

        // ---- prime the weight pipeline with sub-chunk 0 ----
        uint4 wv[CW], wvN[CW];
        float sc[CW], scN[CW];
        {
            unsigned int wb, gb;
            lane_off(kk0, k, lane, wb, gb);
            #pragma unroll
            for (int i = 0; i < CW; ++i) {
                if (cols[i] < n) {
                    wv[i] = __ldcs(reinterpret_cast<const uint4*>(&qweight[colw[i] + wb]));
                    sc[i] = __half2float(scales[colg[i] + gb]);
                } else { wv[i] = make_uint4(0u, 0u, 0u, 0u); sc[i] = 0.0f; }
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
                        wvN[i] = __ldcs(reinterpret_cast<const uint4*>(&qweight[colw[i] + wb]));
                        scN[i] = __half2float(scales[colg[i] + gb]);
                    } else { wvN[i] = make_uint4(0u, 0u, 0u, 0u); scN[i] = 0.0f; }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < CW; ++i) { wvN[i] = make_uint4(0u, 0u, 0u, 0u); scN[i] = 0.0f; }
            }

            __align__(16) float xr[MROWS][4];
            const float* p = sx + s * SUBC + 4 * lane;
            #pragma unroll
            for (int qq = 0; qq < 8; ++qq) {            // eight quarters of 4 kk
                #pragma unroll
                for (int r = 0; r < MROWS; ++r)
                    *reinterpret_cast<float4*>(&xr[r][0]) =
                        *reinterpret_cast<const float4*>(p + r * KC + qq * 128);
                #pragma unroll
                for (int i = 0; i < CW; ++i) {
                    if (cols[i] >= n) continue;
                    const uint4        wi  = wv[i];
                    const unsigned int pk  = (qq < 2) ? wi.x : (qq < 4) ? wi.y : (qq < 6) ? wi.z : wi.w;
                    const float        scl = sc[i];
                    const int          nb  = 4 * (qq & 1);
                    #pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        const float w = nib_m8((pk >> (4 * (nb + jj))) & 15u) * scl;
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
