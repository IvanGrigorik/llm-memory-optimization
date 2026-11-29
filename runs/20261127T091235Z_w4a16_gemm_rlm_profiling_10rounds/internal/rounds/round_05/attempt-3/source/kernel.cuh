
// W4A16 GEMM: y[m][n] = sum_k x[m][k] * ((nibble-8) * scale_{k/128}[n]); x,y FP16, weights int4.
// Rewrite of the baseline applying these strategies, in priority order:
//  * Uncoalesced access: the baseline let threadIdx.x walk columns while reading column-major
//    weights (n*k/8 words apart). Now every global access is coalesced: warp lane j reads the
//    16 B slot j of 8 adjacent columns for one 128-code group (threads walk the k words of a
//    column), and the per-column transpose the dot product needs happens in shared memory.
//  * Missing reuse: one shared x tile (ROWS rows x 512 codes, decoded once per k-pass) feeds all
//    256 columns of the block, and a staged weight slot is consumed by all ROWS rows at once.
//  * Unvectorized loads: 16 B loads/stores everywhere (uint4 weights, 8 x codes per uint4 -> one
//    int4 pixel pack) and __dp4a for four integer products.
// Exactness: codes c = nib-8 in [-8,7] and pixels xq = 16*x + 128 in [0,255] (x on the 1/16 grid)
// give 16*x*c = xq*c - 16*c exactly; per-group integer sums are exact in int32, so each output
// rounds once: FP32 combine of the per-group (int_sum - 16*code_sum) * scale terms, one FP16 cast.
// Block = 256 columns x ROWS rows; four threads cooperate on a column (lane%4 = slot j supplies
// code words 2j, 2j+1 of the group's 32 words, sx[st][j][*] holds those codes' pixels).
// Shared: PASS_STEPS=2 staged groups (2 x 16 KB weight slots) + 256 B of pixels = 33 KB/block.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;
constexpr int TPB = 256;
constexpr int COLS = 256;
constexpr int ROWS = 4;
constexpr int PASS_STEPS = 2;   // 128-code groups staged per pass (pass = 256 codes)

__global__ void w4_prepare_scales(const __half* __restrict__ scales, __half* __restrict__ packed_s, int n,
                                  int steps) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int g = blockIdx.y;
    if (col < n) packed_s[static_cast<std::size_t>(g) * n + col] = scales[static_cast<std::size_t>(col) * steps + g];
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    cudaMemcpyAsync(packed_w, qweight, static_cast<std::size_t>(n) * (k / 8) * sizeof(unsigned int),
                    cudaMemcpyDeviceToDevice, stream);
    const int steps = k / W4_GROUP;
    const dim3 grid((n + COLS - 1) / COLS, steps);
    w4_prepare_scales<<<grid, 256, 0, stream>>>(scales, packed_s, n, steps);
}

// two packed __half2 values -> xq = 16*x + 128 per 16-bit lane, spread into 4 byte lanes
__device__ __forceinline__ unsigned int w4_pixel2(unsigned int h2) {
    const unsigned int a = __dp4a(h2, 0x08000800u, 0u);  // 8*hi + 8*lo per 16-bit lane
    return (a * 16u + 0x00800080u) & 0x00ff00ffu;
}

__device__ __forceinline__ unsigned int w4_pack4(unsigned int p0, unsigned int p1, unsigned int p2, unsigned int p3) {
    return p0 | (p1 << 8) | (p2 << 16) | (p3 << 24);
}

__device__ __forceinline__ int w4_sum4(int p) {
    return (p & 0xff) + ((p >> 8) & 0xff) + ((p >> 16) & 0xff) + (p >> 24);
}

// 4 nibbles of one word -> 4 values in 4 byte lanes (0..15, no lane crossings) for __dp4a.
__device__ __forceinline__ unsigned int w4_codes(unsigned int w) {
    return (w & 15u) | ((w & 240u) << 4) | ((w & 3840u) << 8) | ((w & 61440u) << 12);
}

__global__ void __launch_bounds__(TPB) w4a16_gemm_kernel(
    const __half* __restrict__ x, const unsigned int* __restrict__ qweight, const __half* __restrict__ scales,
    __half* __restrict__ y, int n, int k, int m) {
    __shared__ uint4 sw[PASS_STEPS][COLS * 4];  // staged weight slots of the pass (16 KB per stage)
    __shared__ int sx[PASS_STEPS][4][ROWS];     // pixel words (step, code word j, row)

    const int c0 = blockIdx.x * COLS;
    const int r0 = blockIdx.y * ROWS;
    const int lane = threadIdx.x & 31;
    const int j = threadIdx.x & 3;
    const int col = c0 + threadIdx.x;
    const int64_t words = static_cast<int64_t>(k) / 8;

    float acc[PASS_STEPS][ROWS];  // sum of xq * code per (group of the pass, row)
    int nsum[PASS_STEPS][ROWS];   // exact sum of the group's codes (for the -16*sum(c) part)
#pragma unroll
    for (int gi = 0; gi < PASS_STEPS; ++gi)
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            acc[gi][r] = 0.0f;
            nsum[gi][r] = 0;
        }
    float out[ROWS];  // finished outputs: one FP32 rounding path per output
#pragma unroll
    for (int r = 0; r < ROWS; ++r) out[r] = 0.0f;

    for (int pass = 0; pass < k; pass += PASS_STEPS * W4_GROUP) {
        const int left = k - pass;
        const int steps = left < PASS_STEPS * W4_GROUP ? left / W4_GROUP : PASS_STEPS;
        // (1) coalesced staged load of the pass's weight slots: one 16 B slot per thread
        for (int t = threadIdx.x; t < steps * COLS; t += TPB) {
            const int st = t >> 8;
            const int slot = t & 255;
            const unsigned int* src = qweight + static_cast<int64_t>(c0 + (slot >> 2)) * words + pass / 8 + st * 16 +
                                      (slot & 3) * 2;
            sw[st][slot] = *reinterpret_cast<const uint4*>(src);
        }
        // (2) x tile of the pass as int4 pixels (one uint4 = 8 codes of one row and 128-code step)
        for (int t = threadIdx.x; t < steps * ROWS * 4; t += TPB) {
            const int st = t / (ROWS * 4);
            const int rr = (t >> 2) % ROWS;
            const int nw = t & 3;
            const int r = r0 + rr;
            int v = 0;
            if (r < m) {
                const unsigned int* xr = reinterpret_cast<const unsigned int*>(x) + static_cast<int64_t>(r) * (2 * words);
                const int w = pass / 8 + st * 16 + nw * 4;
                v = static_cast<int>(w4_pack4(w4_pixel2(xr[w]), w4_pixel2(xr[w + 1]), w4_pixel2(xr[w + 2]),
                                              w4_pixel2(xr[w + 3])));
            }
            sx[st][nw][rr] = v;
        }
        __syncthreads();
        // (3) this worker's codes: its column's slot j, two int4 code words per step
        int cw[PASS_STEPS][2];
        for (int st = 0; st < steps; ++st) {
            const uint4 v = sw[st][(lane << 2) + j];
            cw[st][0] = static_cast<int>(w4_codes(v.x));
            cw[st][1] = static_cast<int>(w4_codes(v.z));
        }
        // (4) products: codes of words 2j, 2j+1 of the step against the pixels holding those codes
        for (int st = 0; st < steps; ++st) {
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const unsigned int p = static_cast<unsigned int>(sx[st][j][r]);
                unsigned int v = __dp4a(static_cast<unsigned int>(cw[st][0]), p, 0u);
                v = __dp4a(static_cast<unsigned int>(cw[st][1]), p, v);
                acc[st][r] += static_cast<float>(static_cast<int>(v));
                nsum[st][r] += w4_sum4(cw[st][0]) + w4_sum4(cw[st][1]);
            }
        }
        // (5) fold this pass's groups into the outputs in FP32 and reset the pass accumulators
        const int gbase = pass / W4_GROUP;
#pragma unroll
        for (int st = 0; st < PASS_STEPS; ++st) {
            if (st < steps) {
                const float sc = __half2float(scales[static_cast<std::size_t>(gbase + st) * n + col]);
#pragma unroll
                for (int r = 0; r < ROWS; ++r)
                    out[r] += sc * (acc[st][r] - 16.0f * static_cast<float>(nsum[st][r]));
            }
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                acc[st][r] = 0.0f;
                nsum[st][r] = 0;
            }
        }
        __syncthreads();
    }
    const int rows = (m - r0) < ROWS ? (m - r0) : ROWS;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        if (r < rows) y[static_cast<int64_t>(r0 + r) * n + col] = __float2half_rn(out[r]);
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y,
                              int m, int n, int k, cudaStream_t stream) {
    const dim3 grid((n + COLS - 1) / COLS, (m + ROWS - 1) / ROWS);
    w4a16_gemm_kernel<<<grid, TPB, 0, stream>>>(x, packed_w, packed_s, y, n, k, m);
}
