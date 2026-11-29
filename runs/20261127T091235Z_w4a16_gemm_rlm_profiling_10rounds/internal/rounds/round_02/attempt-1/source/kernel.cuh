
// W4A16 GEMM: y[m][n] = x[m][k] (FP16) * W[n][k] (int4, one FP16 scale per 128 weights), FP16 out.
//
// Round 0 (seed) was deeply uncoalesced and unvectorized: one thread per output column, so the
// lanes of a warp walked packed_w 512 B apart, and every weight word cost 8 scalar 16-bit loads.
// This rewrite keeps its exact math (FP32 accumulation, one rounding at the end) and changes only
// how bytes are moved:
//
//  * coalesced weights: prepare transposes packed_w into [k/8][n] words.  A warp covers 32
//    columns per 16 B slot and lane l reads 4 consecutive columns at k = 32g + 4l, so the four
//    loads of one instruction touch 4 x 64 B of consecutive memory (fully coalesced), and each
//    16 B load carries 16 codes.
//  * vectorized: 128-bit loads for the weight slots and for the decoded x words; 128-bit stores
//    for y.
//  * codes are folded in prepare: byte b of a packed_w word is (nibble - 8) & 0xFF (the
//    sign-extended int8 code), so the inner loop needs no nibble unpacking -- one AND gives the
//    low-nibble codes, (b & 0xF0) the high-nibble ones.
//  * x is widened once per call into words whose byte b is (16*x[8kk+b] + 128), i.e. the exact
//    int8 code of x in 1/16 units, so __dp4a gives exact integer dot products.
//  * exact per-column correction (codes folded by -8, x scaled by 16): with S0 = sum_g scale_g
//    and S1 = sum_g 128*scale_g, out = sum_g scale_g * dot_g + 128*S1 - 16*S0.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;  // weights per scale along k

// packed_w : [k/8][n] uint32; word kk holds weights k = 8kk..8kk+7 of column c as folded int8
//            codes, byte b <-> weight 8kk+b.
// packed_s : [k/128][n] halves (transposed scales), followed by n __half2 correction pairs
//            (128*S1, 16*S0).

__host__ inline void* w4a16_scratch(std::size_t bytes) {
    static void* p = nullptr;
    static std::size_t cap = 0;
    if (bytes > cap) {
        if (p) cudaFree(p);
        cudaMalloc(&p, bytes);
        cap = bytes;
    }
    return p;
}

__global__ void w4a16_prepare_kernel(const unsigned int* __restrict__ qweight, const __half* __restrict__ scales,
                                     unsigned int* __restrict__ packed_w, __half* __restrict__ packed_s,
                                     __half2* __restrict__ corr, int n, int k) {
    const int nw = k / 8;
    const int ng = k / W4_GROUP;
    const unsigned int* src = qweight + static_cast<std::size_t>(blockIdx.y) * nw;
    unsigned int* dst = packed_w + static_cast<std::size_t>(blockIdx.y) * n;
    for (int c = threadIdx.x; c < n; c += blockDim.x)
        dst[c] = (src[static_cast<std::size_t>(c) * nw + blockIdx.y] & 0x0F0F0F0Fu) + 0x08080808u;

    if (blockIdx.y == 0) {
        for (int g = blockIdx.z; g < ng; g += gridDim.z) {
            for (int c = threadIdx.x; c < n; c += blockDim.x)
                packed_s[static_cast<std::size_t>(g) * n + c] = scales[static_cast<std::size_t>(c) * ng + g];
        }
        for (int c = threadIdx.x; c < n; c += blockDim.x) {
            const __half* s = scales + static_cast<std::size_t>(c) * ng;
            float sum = 0.f;
            for (int g = 0; g < ng; ++g) sum += __half2float(s[g]);
            corr[c] = __floats2half2_rn(sum * 128.0f, sum * 16.0f);
        }
    }
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    __half2* corr = reinterpret_cast<__half2*>(packed_s + static_cast<std::size_t>(k / W4_GROUP) * n);
    const int ng = k / W4_GROUP;
    const dim3 grid(1, k / 8, ng < 32 ? ng : 32);
    w4a16_prepare_kernel<<<grid, 128, 0, stream>>>(qweight, scales, packed_w, packed_s, corr, n, k);
}

// x -> xd: [m][k/8] words, byte b of word kk = 16*x[8kk+b] + 128 (exact int8, x on the 1/16 grid).
// The conversion goes through the integer pipe (__half2int_rn on the exact multiples), four
// 16-bit words per 16 B slot; one call per launch, then 128-bit loads in the main loop.
__global__ void w4a16_decode_x_kernel(const __half* __restrict__ x, unsigned int* __restrict__ xd, int m, int k) {
    const int kw = k / 8;
    const int nslot = kw / 4;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * nslot) return;
    const int r = idx / nslot;
    const int slot = idx - r * nslot;
    const int4 v = reinterpret_cast<const int4*>(x + static_cast<std::size_t>(r) * k)[slot];
    unsigned int o[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned int w01 = static_cast<unsigned int>((&v.x)[i]);
        const int b0 = __half2int_rn(__ushort_as_half(static_cast<unsigned short>(w01 & 0xFFFFu))) + 8;
        const int b1 = __half2int_rn(__ushort_as_half(static_cast<unsigned short>(w01 >> 16))) + 8;
        const unsigned int c0 = static_cast<unsigned int>(b0 * 16);
        const unsigned int c1 = static_cast<unsigned int>(b1 * 16);
        o[i] = c0 | (c1 << 16);
    }
    reinterpret_cast<int4*>(xd)[static_cast<std::size_t>(r) * nslot + slot] =
        make_int4(static_cast<int>(o[0]), static_cast<int>(o[1]), static_cast<int>(o[2]), static_cast<int>(o[3]));
}


// ---------------- main GEMM ----------------
// Block: 256 threads = 8 warps.  Warp w owns the 32 consecutive columns c0+32w .. +31; lane l
// owns column c0+32w+l for all m rows.  Work tile: COLS x ROWS (=256 x 64) outputs.
// Shared per step (KSTEP = 512 weights): x tile [ROWS][KSTEP/8] words (16 KB) + transposed scales
// [KSTEP/128][COLS] halves (1 KB).  Both staged with 16 B coalesced loads.
// Weight stream, per group g (32 columns of words = 256 weights): lane l loads the 16 B slot of
// words 32g+4l .. 32g+4l+3 for its own column -> the 4 instructions of a warp cover
// 4 x 64 B of consecutive memory (coalesced), 16 codes each.
constexpr int COLS = 256;         // block threads == columns per block
constexpr int ROWS = 64;          // rows per block
constexpr int KSTEP = 512;        // k elements per step
constexpr int KWS = KSTEP / 8;    // words per step (64)
constexpr int GROUPS = KWS / 32;  // 2 groups of 32 words (256 weights) per step
constexpr int SLOTS = KWS / 16;   // 16 B slots per tile row (4)
constexpr int NGSTEP = KWS / W4_GROUP;  // 4 scale groups per step

__global__ void __launch_bounds__(COLS)
w4a16_gemm_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ packed_w,
                  const __half* __restrict__ packed_s, __half* __restrict__ y, const unsigned int* __restrict__ xd,
                  const __half2* __restrict__ corr, int m, int n, int k) {
    __shared__ unsigned int xs[ROWS][KWS];
    __shared__ __half sc[NGSTEP][COLS];

    const int kw = k / 8;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int tid = threadIdx.x;
    const int c0 = blockIdx.x * COLS;
    const int col = c0 + warp * 32 + lane;
    const int r0 = blockIdx.y * ROWS;
    const int rows = min(ROWS, m - r0);
    const int steps = kw / KWS;
    const int nslot = kw / 4;

    const int4* xrow = reinterpret_cast<const int4*>(xd) + static_cast<std::size_t>(r0) * nslot;
    const unsigned int* wcol = packed_w + col;             // + word * n
    const __half* scol = packed_s + c0;                    // + g * n + column-in-block

    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.f;

    constexpr int XITER = ROWS * SLOTS / COLS;          // 1
    constexpr int SITER = NGSTEP * COLS / COLS;         // 4

    for (int st = 0; st < steps; ++st) {
        // x tile: 64 rows x 4 slots; each thread moves one 16 B slot
        {
            const int4* src = xrow + static_cast<std::size_t>(st) * SLOTS;
#pragma unroll
            for (int i = 0; i < XITER; ++i) {
                const int idx = tid + i * COLS;
                const int r = idx / SLOTS;
                const int s = idx - r * SLOTS;
                if (r < rows) reinterpret_cast<int4*>(&xs[r][0])[s] = src[r * nslot + s];
            }
        }
        // scales: 4 groups x 256 columns; each thread moves 8 halves (16 B)
#pragma unroll
        for (int i = 0; i < SITER; ++i) {
            const int idx = tid + i * COLS;
            const int g = idx / (COLS / 8);
            const int c = (idx - g * (COLS / 8)) * 8;
            *reinterpret_cast<int4*>(&sc[g][c]) =
                *reinterpret_cast<const int4*>(scol + static_cast<std::size_t>(st * NGSTEP + g) * n + c);
        }
        __syncthreads();

#pragma unroll
        for (int g = 0; g < GROUPS; ++g) {
            const float sv = __half2float(sc[2 * g + (lane >> 2)][warp * 32 + lane]);
            const int4 wv = *reinterpret_cast<const int4*>(wcol + static_cast<std::size_t>(st * KWS + 32 * g + 4 * lane) * n);
            const unsigned int a0 = static_cast<unsigned int>(wv.x), a1 = static_cast<unsigned int>(wv.y);
            const unsigned int a2 = static_cast<unsigned int>(wv.z), a3 = static_cast<unsigned int>(wv.w);
            const int lb0 = static_cast<int>(__byte_perm(a0, a1, 0x6420));
            const int hb0 = static_cast<int>(__byte_perm(a0, a1, 0x7531));
            const int lb1 = static_cast<int>(__byte_perm(a2, a3, 0x6420));
            const int hb1 = static_cast<int>(__byte_perm(a2, a3, 0x7531));
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const unsigned int xw = xs[r][32 * g + 4 * lane];
                int p = __dp4a(static_cast<int>(xw), lb0, 0);
                p = __dp4a(static_cast<int>(xw), hb0, p);
                p = __dp4a(static_cast<int>(xw), lb1, p);
                p = __dp4a(static_cast<int>(xw), hb1, p);
                acc[r] += static_cast<float>(p) * sv;
            }
        }
        __syncthreads();
    }

    const __half2 tw = corr[col];
    const float res = 128.0f * __low2float(tw) - 16.0f * __high2float(tw);
    if (col < n) {
        __half* yrow = y + static_cast<std::size_t>(r0) * n + col;
        for (int r = 0; r < rows; ++r) yrow[static_cast<std::size_t>(r) * n] = __float2half_rn(acc[r] + res);
    }
    (void)x;
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    unsigned int* scratch = reinterpret_cast<unsigned int*>(w4a16_scratch(static_cast<std::size_t>(64) * k));
    const __half2* corr = reinterpret_cast<const __half2*>(packed_s + static_cast<std::size_t>(k / W4_GROUP) * n);
    const int slots = m * (k / 32);
    if (slots > 0) w4a16_decode_x_kernel<<<(slots + 127) / 128, 128, 0, stream>>>(x, scratch, m, k);
    const dim3 grid((n + COLS - 1) / COLS, (m + ROWS - 1) / ROWS);
    w4a16_gemm_kernel<<<grid, COLS, 0, stream>>>(x, packed_w, packed_s, y, scratch, corr, m, n, k);
}
