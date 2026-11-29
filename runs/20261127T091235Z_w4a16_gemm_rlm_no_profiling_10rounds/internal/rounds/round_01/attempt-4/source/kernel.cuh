// W4A16 GEMM (4-bit weights, FP16 activations, FP16 output). Only this file is editable.
// Applied: vectorized 16 B int4 weight loads (one uint4 = 32 weights, one scale per 128 k) and shared-memory
// reuse of x: one warp-private x tile [8 rows][BK+8] is loaded per group of 8 rows and shared by all 8 output
// columns of each thread. Block = 8 warps, each covering a disjoint column group of 32 columns.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k
constexpr int BM = 16;         // rows of y per block
constexpr int BN = 256;        // cols of y per block
constexpr int THREADS = 256;
constexpr int KC = 8;          // k elements per column chunk (one uint4 = 32 weights = 4 chunks)
constexpr int BK = 64;         // k elements per x tile (one 128-weight scale group)
constexpr int XS = BK + 8;     // padded shared x row length (avoids bank conflicts on column walks)

// Every warp stages its own 8-row x tile, so no block-wide barrier is needed and no tile is shared between warps.
__global__ void __launch_bounds__(THREADS) w4a16_gemm_kernel(const __half* __restrict__ x,
                                                             const unsigned int* __restrict__ W,
                                                             const __half* __restrict__ S,
                                                             __half* __restrict__ y, int rows, int n, int k) {
    __shared__ __half sx[8][8][XS];  // [warp][row in group][k]
    const int tid = threadIdx.x;
    const int warp = tid >> 5;      // 8 warps
    const int lane = tid & 31;      // 8 lanes per column group
    const int cg = warp;            // column group of 32 columns
    const int srow0 = 0;            // each warp owns rows [srow0, srow0+8)
    const int col0 = blockIdx.x * BN + cg * 32 + lane * 4;
    const int nrow = blockIdx.y * BM + srow0;
    const int rmax = rows - nrow;   // rows available for this warp (<= 8)
    const int kwords = k >> 3;

    const unsigned int* wptr = W + static_cast<std::size_t>(col0) * kwords;
    const __half* sptr = S + static_cast<std::size_t>(col0) * (k / W4_GROUP);

    float acc[8];                   // 4 columns x 2 nibbles
    #pragma unroll
    for (int c = 0; c < 8; ++c) acc[c] = 0.f;

    for (int k0 = 0; k0 < k; k0 += BK) {
        const int klen = min(BK, k - k0);
        // stage 8 rows x BK halves: 2 stores of 8 halves per lane
        #pragma unroll
        for (int it = 0; it < (8 * BK) / (32 * 8); ++it) {
            const int e = (it * 32 + lane) * 8;
            const int rr = e / BK, cc = e % BK;
            const int gr = k0 + cc;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (rr < rmax && gr < k) {
                v = *reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(nrow + rr) * k + gr);
            }
            *reinterpret_cast<uint4*>(&sx[warp][rr][cc]) = v;
        }
        __syncwarp();

        #pragma unroll 1
        for (int kk = 0; kk < klen; kk += KC) {
            const float s = __half2float(sptr[(k0 + kk) >> 7]);
            const uint4 q = *reinterpret_cast<const uint4*>(wptr + ((k0 + kk) >> 3));
            const int nib[8] = {int(q.x & 15u), int((q.x >> 4) & 15u), int(q.y & 15u), int((q.y >> 4) & 15u),
                                int(q.z & 15u), int((q.z >> 4) & 15u), int(q.w & 15u), int((q.w >> 4) & 15u)};
            float a[8];
            #pragma unroll
            for (int kx = 0; kx < 8; ++kx) a[kx] = __half2float(sx[warp][lane][kk + kx]);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const float w0 = static_cast<float>(nib[2 * u] - 8) * s;
                const float w1 = static_cast<float>(nib[2 * u + 1] - 8) * s;
                acc[2 * u] = fmaf(a[2 * u], w0, acc[2 * u]);
                acc[2 * u + 1] = fmaf(a[2 * u + 1], w1, acc[2 * u + 1]);
            }
        }
        __syncwarp();
    }

    if (lane < rmax && col0 + 3 < n) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            *reinterpret_cast<__half2*>(y + static_cast<std::size_t>(nrow + lane) * n + col0 + 2 * u) =
                __floats2half2_rn(acc[2 * u], acc[2 * u + 1]);
        }
    }
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    cudaMemcpyAsync(packed_w, qweight, static_cast<std::size_t>(n) * (k / 8) * sizeof(unsigned int),
                    cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(packed_s, scales, static_cast<std::size_t>(n) * (k / W4_GROUP) * sizeof(__half),
                    cudaMemcpyDeviceToDevice, stream);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w,
                             const __half* packed_s, __half* y, int m, int n, int k, cudaStream_t stream) {
    const int rows = m > BM ? BM : m;
    const dim3 grid((n + BN - 1) / BN, (m + BM - 1) / BM);
    w4a16_gemm_kernel<<<grid, THREADS, 0, stream>>>(x, packed_w, packed_s, y, rows, n, k);
    if (rows < m) {  // leftover rows (m > 16)
        const int wide = (n + BN - 1) / BN;
        w4a16_gemm_kernel<<<dim3(wide, m - rows), THREADS, 0, stream>>>(
            x + static_cast<std::size_t>(rows) * k, packed_w, packed_s,
            y + static_cast<std::size_t>(rows) * n, m - rows, n, k);
    }
}
