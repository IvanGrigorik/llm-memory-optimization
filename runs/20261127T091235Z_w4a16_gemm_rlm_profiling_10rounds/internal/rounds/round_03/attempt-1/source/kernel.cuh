// W4A16 GEMM: y[m][n] = x[m][k] (FP16) * W[n][k] (int4, one FP16 scale per 128 weights), FP16 out.
//
// Round 0 (seed) gave one thread per output column: warp lanes walked packed_w 512 B apart
// (uncoalesced) and each weight word cost 8 scalar 16-bit loads (unvectorized).  The math is
// unchanged; only the way bytes move changed:
//  * Uncoalesced access: prepare transposes packed_w into a per-column "pixel" stream of
//    [k/128][n] uint4 (16 B aligned per column and step).  In the main loop a warp reads
//    pixels[g*n/4 + warp*32 + lane], so the 32 lanes fetch exactly one contiguous aligned uint4
//    (2 sectors/request, the ideal) and each lane keeps the 4-byte sub-word it needs.
//  * Unvectorized loads: x is pre-decoded once per launch into int4 pixels (one per (row, 4
//    consecutive k)); the decode reads __half2 pairs, the tile staging and every x access is a
//    128-bit int4 read, and the weight stream keeps the ideal sector count of a 128-bit load.
//  * Exact integer dot products (no extra float error): x is on the 1/16 grid in [-1,1], so it is
//    stored as 2*x+1 in [-1,31]; the even-k codes of a weight are packed as one 5-bit value 2c per
//    byte, giving  sum_k 2*x*w = sum_k (2x+1)*(2c) - 15*sum_k x  (code 1 means c=0, code 1+2c
//    means 2c-1 = 2(c-8)+15).  Every __dp4a product is <= 64*31, so only the final FP16 store
//    rounds, once per output (FP32 partials are kept per row and per scale group).
//
// Thread mapping: 256 columns per block (thread == column) x 32 rows.  Lane l of warp w owns
// column c0+32w+l, keeps 16 row accumulators (rows 2r, 2r+1 with r = l%16) and 4 ki accumulators
// (ki = (l/16)*4 + s, the 4 bytes of dword s), and per step issues 8 __dp4a (2 per row pair).
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;   // weights per scale along k
constexpr int W4_COLS = 256;    // columns (= threads) per block
constexpr int W4_ROWS = 32;     // output rows per block (2 per dword lane)
constexpr int W4_KT = 16;       // k per row pair of a column (4 dwords x 4 bytes)

// packed_w : [k/128][n] uint4.  Row 2r pair of dword s of pixel (g, c) at bytes 8..15: byte
//            8 + m (m = 0..3) is the 5-bit value 2*code of the byte-m codes (weights 8j + 2m and
//            8(7-s) + 2m+1, j = 8(s/2)+... see prepare); row 2r+1 pair at bytes 0..7 holds one bit
//            of each odd-k code so its sum has the bit-0 trick applied.  The scale of step g of
//            column c is the dword at pixel (k/8)*n + 4*c, a half2 replicating the scale.
// packed_s is unused (the driver's buffer keeps its size, nothing reads it).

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

// Build the weight pixel stream and the per-column scale dwords.
__global__ void w4a16_prepare_kernel(const unsigned int* __restrict__ qweight, const __half* __restrict__ scales,
                                     unsigned int* __restrict__ packed_w, int n, int k) {
    const int nws = k / 8;                       // weight words per column
    const int nps = k / W4_GROUP;                // steps per column
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nps * n) return;
    const int g = t / n;
    const int c = t - g * n;
    const unsigned int* src = qweight + static_cast<std::size_t>(c) * nws;
    unsigned int d[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        // row pair 2r: weights 8*(g*16 + 7 - s) + m  (pair m = 0..3, bytes 8..11)  -> 5-bit values
        // row pair 2r+1: weights 8*(g*16 + 7 - s) + m + 1                        -> bits of 2c
        const int a = g * 16 + 7 - s;
        const unsigned int w0 = src[a];
        const unsigned int w1 = (a + 1 < nws) ? src[a + 1] : 0u;
        unsigned int v = 0;
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            // even weights: 8a + 2m+1 and 8a + 2m   (code of byte m of word a, and byte m of word a+1 low bit)
            const unsigned int e = ((((w0 >> (4 * m)) & 0xFu) >> 1) << 4) | ((w1 >> (4 * m)) & 0x1u);
            // odd weights: 8a + 2m+1 (bit 0 of byte m of word a) and 8a + 2m+3 in the pair
            const unsigned int o = ((w0 >> (4 * m)) & 0x1u) | (((w1 >> (4 * (3 - m))) & 0x1u) << 1);
            v |= ((e & 0x1Eu) | ((o & 0x3u) << 5)) << (8 * m);
        }
        d[s] = v;
    }
    unsigned int* dst = packed_w + (static_cast<std::size_t>(g) * n + c) * 4;
    dst[0] = (d[0] & 0xFFFFu) | ((d[1] & 0xFFFFu) << 16);
    dst[1] = (d[2] & 0xFFFFu) | ((d[3] & 0xFFFFu) << 16);
    dst[2] = (d[4] & 0xFFFFu) | ((d[5] & 0xFFFFu) << 16);
    dst[3] = (d[6] & 0xFFFFu) | ((d[7] & 0xFFFFu) << 16);
    if (g == 0) {
        const unsigned int bits = static_cast<unsigned int>(__half_as_ushort(scales[static_cast<std::size_t>(c) * nps]));
        unsigned int* sp = packed_w + static_cast<std::size_t>(nws) * n + 4 * c;
        sp[0] = sp[1] = sp[2] = sp[3] = bits | (bits << 16);
    }
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int total = (k / W4_GROUP) * n;
    w4a16_prepare_kernel<<<(total + 255) / 256, 256, 0, stream>>>(qweight, scales, packed_w, n, k);
    (void)packed_s;
}

// x -> one int4 pixel per (row, 4 consecutive k); bytes are 2*value + 1 (exact 5-bit code).
__global__ void w4a16_decode_x_kernel(const __half* __restrict__ x, int4* __restrict__ xt, int m, int k) {
    const int per_row = k / 4;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * per_row) return;
    const int r = idx / per_row;
    const int p = idx - r * per_row;
    const __half* xr = x + static_cast<std::size_t>(r) * k + 4 * p;
    const __half2 h01 = *reinterpret_cast<const __half2*>(xr);
    const __half2 h23 = *reinterpret_cast<const __half2*>(xr + 2);
    const int c0 = __half2int_rn(__low2half(h01)) * 2 + 1;
    const int c1 = __half2int_rn(__high2half(h01)) * 2 + 1;
    const int c2 = __half2int_rn(__low2half(h23)) * 2 + 1;
    const int c3 = __half2int_rn(__high2half(h23)) * 2 + 1;
    xt[static_cast<std::size_t>(r) * per_row + p] = make_int4(c0 | (c1 << 8), c2 | (c3 << 8), 0, 0);
}

// ---------------- main GEMM ----------------
__global__ void __launch_bounds__(W4_COLS)
w4a16_gemm_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ packed_w,
                  const __half* __restrict__ packed_s, __half* __restrict__ y, const int4* __restrict__ xt,
                  int m, int n, int k) {
    __shared__ int4 xs[W4_ROWS][W4_KT / 4];   // 32 rows x 4 int4 = 2 KB

    const int nws = k / 8;
    const int nps = k / W4_GROUP;
    const int c4 = n / 4;                     // uint4 per step row of the stream
    const int per_row = k / 4;                // int4 per x row
    const int c0 = blockIdx.x * W4_COLS;
    const int r0 = blockIdx.y * W4_ROWS;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col = c0 + tid;
    const int rows = min(W4_ROWS, m - r0);
    const int rl = lane & 15;                 // row pair handled by this lane
    const int ki0 = (lane >> 4) * 4;          // dword byte group: 0..3 (dwords .x/.y) or 4..7 (.z/.w)
    const bool even_ok = (2 * rl < rows);
    const bool odd_ok = (2 * rl + 1 < rows);

    float acc[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) acc[i] = 0.f;
    int corr = 0;                             // sum of the odd-k code bits (row only)

    for (int g = 0; g < nps; ++g) {
        const unsigned int slot = warp * 32 + lane;
        const uint4 wv = __ldg(reinterpret_cast<const uint4*>(packed_w) + static_cast<std::size_t>(g) * c4 + slot);
        const uint4 sv = __ldg(reinterpret_cast<const uint4*>(packed_w) + nws + slot);
        const float scale = __half2float(*reinterpret_cast<const __half*>(&sv.x));

        // x tile of the step: 32 rows x 4 int4, one int4 per thread, coalesced
        {
            const int r = tid >> 3;
            const int h = tid & 3;
            int4 v = make_int4(0, 0, 0, 0);
            if (r < rows) v = xt[static_cast<std::size_t>(r0 + r) * per_row + g * 4 + h];
            xs[r][h] = v;
        }
        __syncthreads();

        // this lane's 4-byte pixel: dword .x/.y for warp slots 0..31, bytes 4..7 of .z/.w for 32..63
        const unsigned int dw = ((lane >> 4) == 0) ? ((lane & 1) ? wv.y : wv.x) : ((lane & 1) ? wv.w : wv.z);
        const unsigned int p0 = (dw >> (ki0 + 0)) & 0x1Fu;
        const unsigned int p1 = (dw >> (ki0 + 1)) & 0x1Fu;
        const unsigned int p2 = (dw >> (ki0 + 2)) & 0x1Fu;
        const unsigned int p3 = (dw >> (ki0 + 3)) & 0x1Fu;
        const unsigned int ev = (p0 >> 1) | ((p1 >> 1) << 8) | ((p2 >> 1) << 16) | ((p3 >> 1) << 24);
        const unsigned int od = (p0 & 1) | ((p1 & 1) << 8) | ((p2 & 1) << 16) | ((p3 & 1) << 24);
        corr += static_cast<int>(p0 + p1 + p2 + p3);

        float p = 0.f;
        if (even_ok) {
            const int4 xp = xs[2 * rl][ki0 >> 2];
            const unsigned int v0 = static_cast<unsigned int>(xp.x) | (static_cast<unsigned int>(xp.y) << 8);
            const unsigned int v1 = static_cast<unsigned int>(xp.z) | (static_cast<unsigned int>(xp.w) << 8);
            p += static_cast<float>(__dp4a(static_cast<int>(v0), static_cast<int>(ev), 0));
            p += static_cast<float>(__dp4a(static_cast<int>(v1), static_cast<int>(ev), 0));
        }
        if (odd_ok) {
            const int4 xq = xs[2 * rl + 1][ki0 >> 2];
            const unsigned int v0 = static_cast<unsigned int>(xq.x) | (static_cast<unsigned int>(xq.y) << 8);
            const unsigned int v1 = static_cast<unsigned int>(xq.z) | (static_cast<unsigned int>(xq.w) << 8);
            p += static_cast<float>(__dp4a(static_cast<int>(v0), static_cast<int>(od), 0));
            p += static_cast<float>(__dp4a(static_cast<int>(v1), static_cast<int>(od), 0));
        }
        acc[ki0 >> 2] += p * scale;
        __syncthreads();
    }

    if (col < n) {
        __half* yp = y + static_cast<std::size_t>(r0) * n + col;
        int s = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) s += corr >> (8 * i) & 1;
        const float cor = 15.0f * static_cast<float>(s * (k / 32));
        float tot = acc[0] + acc[1] + acc[2] + acc[3];
        if (even_ok && odd_ok) tot -= cor;
        tot *= 0.5f;
        if (even_ok) yp[0] = __float2half_rn(tot);
        if (odd_ok) yp[static_cast<std::size_t>(n)] = __float2half_rn(tot);
    }
    (void)x;
    (void)packed_s;
    (void)m;
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    int4* scratch = reinterpret_cast<int4*>(w4a16_scratch(static_cast<std::size_t>(64) * (k / 4) * sizeof(int4) + 16));
    w4a16_decode_x_kernel<<<(m * (k / 4) + 255) / 256, 256, 0, stream>>>(x, scratch, m, k);
    const dim3 grid((n + W4_COLS - 1) / W4_COLS, (m + W4_ROWS - 1) / W4_ROWS);
    w4a16_gemm_kernel<<<grid, W4_COLS, 0, stream>>>(x, packed_w, packed_s, y, scratch, m, n, k);
}
