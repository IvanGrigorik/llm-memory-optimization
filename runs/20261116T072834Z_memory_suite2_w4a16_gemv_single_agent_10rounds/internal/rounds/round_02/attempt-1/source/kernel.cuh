// W4A16 GEMV: y[r][c] = sum_kk x[r][kk] * ((nibble-8) * scale[c][kk/128]).
// Block = 256 threads / 8 warps covering 32 output columns (4 per warp).  Lane l of a
// warp takes word l of the k-chunk, so weight loads are one fully coalesced 128 B
// instruction and each word feeds all 4 x rows from registers => weights streamed once.
// New in this version:
//  * shared x staging is double buffered and software pipelined (the LDG for chunk i+1 is
//    issued before the compute of chunk i), so only one __syncthreads per 512-kk chunk.
//  * the shared layout is swizzled so a lane's 8 x values sit at 16-B stride: both the
//    shared store and the shared load are bank-conflict free (4 wavefronts, not 8).
//  * the group scale is folded into the weight ((n-8)*scale, exact) to drop the
//    per-group temporaries.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;

namespace w4g {

constexpr int KP    = 8;               // kk per lane per sub-chunk = one packed word
constexpr int SUBC  = 32 * KP;         // 256 kk / 256 floats per sub-chunk
constexpr int NSUB  = 2;
constexpr int KC    = NSUB * SUBC;     // 512 kk staged per chunk
constexpr int NTH   = 256;
constexpr int NW    = NTH / 32;        // 8 warps
constexpr int CW    = 4;               // columns per warp
constexpr int CTILE = NW * CW;         // 32 columns per block
constexpr int MROWS = 4;               // x rows per block
constexpr int LP    = KC / 8;          // 64 eight-half load items per row
constexpr int BUF   = MROWS * KC;      // floats per shared buffer

// Exact (float)(n - 8) for a 4-bit n: 2^23+n is exact and the subtraction of the
// neighbouring value 2^23+8 is exact (Sterbenz).
__device__ __forceinline__ float nib_m8(unsigned int n) {
    return __uint_as_float(0x4B000000u | n) - 8388616.0f;
}

__device__ __forceinline__ uint4 ld_item(const __half* __restrict__ x, int row, int k,
                                         int kk, int kc, int ll, bool ok) {
    if (!ok || 8 * ll >= kc) return make_uint4(0u, 0u, 0u, 0u);
    return *reinterpret_cast<const uint4*>(x + (std::size_t)row * k + kk + 8 * ll);
}

// store 8 halves (as fp32) at the swizzled positions 4*ln and 128+4*ln of the sub-chunk
__device__ __forceinline__ void stage(float* __restrict__ buf, uint4 raw, int lr, int ls, int ln) {
    union { uint4 v; __half2 h[4]; } u;
    u.v = raw;
    float f[8];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const float2 v = __half22float2(u.h[q]);
        f[2 * q]     = v.x;
        f[2 * q + 1] = v.y;
    }
    float* dst = buf + lr * KC + ls * SUBC;
    *reinterpret_cast<float4*>(dst + 4 * ln)       = make_float4(f[0], f[1], f[2], f[3]);
    *reinterpret_cast<float4*>(dst + 128 + 4 * ln) = make_float4(f[4], f[5], f[6], f[7]);
}

__global__ __launch_bounds__(NTH)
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

    int cols[CW];
    #pragma unroll
    for (int i = 0; i < CW; ++i) cols[i] = col0 + warp * CW + i;

    float acc[CW][MROWS];
    #pragma unroll
    for (int i = 0; i < CW; ++i)
        #pragma unroll
        for (int r = 0; r < MROWS; ++r) acc[i][r] = 0.0f;

    // this thread's staging slot
    const int  lr    = t / LP;          // row inside the block
    const int  ll    = t - lr * LP;     // 8-half block inside that row
    const int  ls    = ll >> 5;         // sub-chunk
    const int  ln    = ll & 31;         // lane inside the sub-chunk
    const bool ld_ok = (lr < rvalid);

    const int nch = (k + KC - 1) / KC;

    // prologue: chunk 0 into buffer 0
    {
        const int kc0 = (k < KC) ? k : KC;
        stage(sx, ld_item(x, row0 + lr, k, 0, kc0, ll, ld_ok), lr, ls, ln);
    }

    for (int ci = 0; ci < nch; ++ci) {
        const int kk0 = ci * KC;
        __syncthreads();                     // buffer (ci&1) fully written

        uint4 nxt;
        if (ci + 1 < nch) {
            const int kk1 = kk0 + KC;
            const int kc1 = (k - kk1 < KC) ? (k - kk1) : KC;
            nxt = ld_item(x, row0 + lr, k, kk1, kc1, ll, ld_ok);   // issued, not waited on
        }

        const float* buf = sx + (ci & 1) * BUF;

        #pragma unroll
        for (int s = 0; s < NSUB; ++s) {
            const int kks = kk0 + s * SUBC;
            if (kks >= k) continue;
            const int  kcs = (k - kks < SUBC) ? (k - kks) : SUBC;
            const bool act = (lane * KP < kcs);

            __align__(16) float xr[MROWS][KP];
            #pragma unroll
            for (int r = 0; r < MROWS; ++r) {
                const float* p = buf + r * KC + s * SUBC;
                *reinterpret_cast<float4*>(&xr[r][0]) =
                    *reinterpret_cast<const float4*>(p + 4 * lane);
                *reinterpret_cast<float4*>(&xr[r][4]) =
                    *reinterpret_cast<const float4*>(p + 128 + 4 * lane);
            }

            const int widx = (kks >> 3) + (act ? lane : 0);
            const int gidx = (kks >> 7) + (act ? (lane >> 4) : 0);

            unsigned int wv[CW];
            float sc[CW];
            #pragma unroll
            for (int i = 0; i < CW; ++i) {
                const int c = cols[i];
                if (c < n) {
                    wv[i] = qweight[(std::size_t)c * wpc + widx];
                    sc[i] = __half2float(scales[(std::size_t)c * gpc + gidx]);
                } else {
                    wv[i] = 0u;
                    sc[i] = 0.0f;
                }
            }

            #pragma unroll
            for (int i = 0; i < CW; ++i) {
                if (cols[i] >= n) continue;
                const unsigned int pk  = wv[i];
                const float        scl = sc[i];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float w = nib_m8((pk >> (4 * j)) & 15u) * scl;
                    #pragma unroll
                    for (int r = 0; r < MROWS; ++r) acc[i][r] += xr[r][j] * w;
                }
            }
        }

        if (ci + 1 < nch) stage(sx + ((ci + 1) & 1) * BUF, nxt, lr, ls, ln);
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
    const int gx = (n + w4g::CTILE - 1) / w4g::CTILE;
    const int gy = (m + w4g::MROWS - 1) / w4g::MROWS;
    const dim3 grid(gx, gy);
    const std::size_t shmem = (std::size_t)2 * w4g::BUF * sizeof(float);
    w4g::w4a16_gemv_kernel<<<grid, w4g::NTH, shmem, stream>>>(x, qweight, scales, y, m, n, k);
}
