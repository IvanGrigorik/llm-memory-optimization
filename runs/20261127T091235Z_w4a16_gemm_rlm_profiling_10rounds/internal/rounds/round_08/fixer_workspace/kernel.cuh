
// W4A16 GEMM: y[m][n] = sum_k x[m][k] * (int4code - 8) * scale, one FP16 scale per 128 weights.
//
// Round 0 was one thread per output element: warp lanes walked packed_w 512 B apart (uncoalesced),
// each weight word cost 8 scalar half loads (unvectorized), and every one of those loads stalled the
// warp (exposed load latency). This rewrite keeps the exact math and changes only how bytes move:
//
// * Uncoalesced access: a block owns 8 columns x 16 rows. A 4-lane group takes one column (lane j ->
//   its own 16 B slot = 4 words = 64 weights), so a warp covers 8 consecutive columns and walks k
//   contiguously: every weight load is one 16 B request per lane with all sectors used. No shared
//   memory transpose is needed; the fetched slots reach all 8 columns through register/shuffle work.
// * prepare keeps the weight bytes verbatim (a plain 16 B copy, one uint4 per thread iteration).
// * Unvectorized loads: int4 (128-bit) weight loads, warp-coalesced 16 B x-tile stores, __half2 x loads (2 values
//   per convert) and one __dp4a per four weights; x-tile rows are padded, and the 8 warps of a block
//   read words (k/4) apart in k, so their shared-memory reads hit different banks.
// * Exposed load latency: the x tile (16 rows x 128 k values, decoded once and reused by all 8 columns
//   x 64 outputs of the block) is staged before the k loop, and inside the loop the next weight int4
//   is issued before the current one is consumed, so its DRAM latency overlaps the 16 __dp4a.
// * Exactness: q' = 8x + 8 is an exact small integer on the 1/16 grid and sum_k q' over 128 weights is
//   in [-4096, 28672], so the per-step float term scale * (sum q'*nib - 8*sum q') is exact in FP32
//   (20-bit mantissa); only the final store rounds to FP16.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

constexpr int W4_GROUP = 128;   // weights per scale along k
constexpr int W4_COLS = 8;      // columns per 4-lane group
constexpr int W4_ROWS = 16;     // output rows per block
constexpr int W4_NT = 256;      // threads per block (8 warps)
constexpr int W4_SPAN = 16;     // 8 warps x 4 lanes -> 16 steps in flight, two per column group
constexpr int W4_XP = 9;        // words per padded x-tile row (8 data words + 1)
constexpr int W4_XBM = W4_XP * 4;

// packed_w[c][W/4][4] with W = k/8: slot w4 of column c holds the four words of k = 32*w4..32*w4+31.
// packed_s[g][c]: scale of column c, weight group g.
__global__ void w4a16_prepare_kernel(const unsigned int* __restrict__ qweight, const __half* __restrict__ scales,
                                     unsigned int* __restrict__ packed_w, __half* __restrict__ packed_s, int n,
                                     int k) {
    const int W = k / 8;
    const int q4 = W / 4;
    const int ng = k / W4_GROUP;
    for (int c = blockIdx.x; c < n; c += gridDim.x) {
        const unsigned int* src = qweight + static_cast<std::size_t>(c) * W;
        uint4* dst = reinterpret_cast<uint4*>(packed_w + static_cast<std::size_t>(c) * W);
        for (int i = threadIdx.x; i < W; i += blockDim.x) dst[i] = reinterpret_cast<const uint4*>(src)[i];
        const __half* s = scales + static_cast<std::size_t>(c) * ng;
        for (int g = threadIdx.x; g < ng; g += blockDim.x) packed_s[static_cast<std::size_t>(g) * n + c] = s[g];
    }
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int blocks = n < 512 ? n : 512;
    w4a16_prepare_kernel<<<blocks, 128, 0, stream>>>(qweight, scales, packed_w, packed_s, n, k);
}

__global__ void __launch_bounds__(W4_NT)
w4a16_gemm_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ qword,
                  const __half* __restrict__ scales, __half* __restrict__ y, int m, int n, int k) {
    __shared__ unsigned int sx[W4_ROWS * W4_XBM + 8];   // x tile: 16 rows x 8 words of q' = 8x + 8
    __shared__ unsigned int sw[W4_SPAN * 34 * 4];       // weight slots [step][34 (32 cols + 2 pad)][4 words]
    __shared__ __half ss[W4_SPAN];                      // scales of the steps in flight

    const int W = k / 8;
    const int q4 = W / 4;
    const int ng = k / W4_GROUP;
    const int c0 = blockIdx.x * (4 * W4_COLS);
    const int r0 = blockIdx.y * W4_ROWS;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col = (warp >> 2) * W4_COLS + (lane >> 2);   // block column of this lane's 4-lane group
    const int lj = lane & 3;                               // weight word slot of this lane
    const int rows = min(W4_ROWS, m - r0);
    const bool valid = (c0 + col) < n;

    // x tile: 16 rows x 128 halves decoded to q' = 8x + 8
    {
        constexpr int NC = 32 * W4_ROWS;   // half2 columns (32 per row)
        for (int i = tid; i < NC; i += W4_NT) {
            const int rr = i >> 5;
            const int cc = i & 31;
            unsigned int packed = 0u;
            if (rr < rows) {
                const __half2 h =
                    __ldg(reinterpret_cast<const __half2*>(x + static_cast<std::size_t>(r0 + rr) * k) + cc);
                const int a = __half2int_rn(__low2half(h)) * 8 + 8;
                const int b = __half2int_rn(__high2half(h)) * 8 + 8;
                packed = static_cast<unsigned int>(a) | (static_cast<unsigned int>(b) << 8);
            }
            sx[rr * W4_XP + cc] = packed;
        }
        for (int i = tid; i < W4_ROWS; i += W4_NT) sx[i * W4_XP + 8] = 0u;
    }

    // rows of this lane: lane in the low half of the tile, lane+16 in the high half
    const unsigned int* xl = &sx[lane * W4_XP];
    const unsigned int* xh = &sx[(lane + 16) * W4_XP];
    const bool need_hi = (r0 + 16 + lane) < m;

    // (c0 + col is a multiple of 4 and q4 a multiple of 4, so every slot is 16 B aligned; the guard
    //  keeps the unused lanes of a column group inside the buffer, qword may be null-ish/small)
    const bool vld4 = (c0 + (col & ~3)) < n;
    const unsigned int* wp = vld4 ? qword + (static_cast<std::size_t>(c0 + (col & ~3)) * q4 + lj) * 4 : qword;
    const int rbase0 = r0 + lane;
    const int rbase1 = r0 + lane + 16;

    float f0 = 0.f;
    float f1 = 0.f;
    for (int sv = 0; sv < ng; sv += W4_SPAN) {
        const int cnt = min(W4_SPAN, ng - sv);
        // coalesced 16 B loads: warp `warp` fetches steps warp, warp+8, ... of this lane's column
        for (int r = warp; r < cnt; r += 8) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(wp + static_cast<std::size_t>(r) * 16 * q4));
            unsigned int* slot = &sw[(r * 34 + lane) * 4];
            slot[0] = v.x;
            slot[1] = v.y;
            slot[2] = v.z;
            slot[3] = v.w;
        }
        if (tid < cnt) {
            // step tid is fetched by warp (tid >> 2), whole 8-column group (tid & 3): coalesced halves,
            // and never past the block's column range even when n is not a multiple of 32
            const int rcol = (warp >> 2) * W4_COLS + (tid & 3);
            const int scol = min(c0 + rcol, n - 1);
            ss[tid] = __ldg(scales + static_cast<std::size_t>(sv + tid) * n + scol);
        }
        __syncthreads();
        // two q' bytes of a tile row as a __dp4a operand (pairs never straddle a word)
        const unsigned int xl0 = xl[0], xl1 = xl[1], xl2 = xl[2], xl3 = xl[3];
        const unsigned int xl4 = xl[4], xl5 = xl[5], xl6 = xl[6], xl7 = xl[7];
        unsigned int xh0 = 0u, xh1 = 0u, xh2 = 0u, xh3 = 0u, xh4 = 0u, xh5 = 0u, xh6 = 0u, xh7 = 0u;
        if (need_hi) {
            xh0 = xh[0]; xh1 = xh[1]; xh2 = xh[2]; xh3 = xh[3];
            xh4 = xh[4]; xh5 = xh[5]; xh6 = xh[6]; xh7 = xh[7];
        }
        const int pl0 = __byte_perm(xl0, xl0, 0x0040), pl1 = __byte_perm(xl0, xl0, 0x0051);
        const int pl2 = __byte_perm(xl0, xl0, 0x0062), pl3 = __byte_perm(xl0, xl0, 0x0073);
        const int pl4 = __byte_perm(xl1, xl1, 0x0040), pl5 = __byte_perm(xl1, xl1, 0x0051);
        const int pl6 = __byte_perm(xl1, xl1, 0x0062), pl7 = __byte_perm(xl1, xl1, 0x0073);
        const int pl8 = __byte_perm(xl2, xl2, 0x0040), pl9 = __byte_perm(xl2, xl2, 0x0051);
        const int pl10 = __byte_perm(xl2, xl2, 0x0062), pl11 = __byte_perm(xl2, xl2, 0x0073);
        const int pl12 = __byte_perm(xl3, xl3, 0x0040), pl13 = __byte_perm(xl3, xl3, 0x0051);
        const int pl14 = __byte_perm(xl3, xl3, 0x0062), pl15 = __byte_perm(xl3, xl3, 0x0073);
        const int pl16 = __byte_perm(xl4, xl4, 0x0040), pl17 = __byte_perm(xl4, xl4, 0x0051);
        const int pl18 = __byte_perm(xl4, xl4, 0x0062), pl19 = __byte_perm(xl4, xl4, 0x0073);
        const int pl20 = __byte_perm(xl5, xl5, 0x0040), pl21 = __byte_perm(xl5, xl5, 0x0051);
        const int pl22 = __byte_perm(xl5, xl5, 0x0062), pl23 = __byte_perm(xl5, xl5, 0x0073);
        const int pl24 = __byte_perm(xl6, xl6, 0x0040), pl25 = __byte_perm(xl6, xl6, 0x0051);
        const int pl26 = __byte_perm(xl6, xl6, 0x0062), pl27 = __byte_perm(xl6, xl6, 0x0073);
        const int pl28 = __byte_perm(xl7, xl7, 0x0040), pl29 = __byte_perm(xl7, xl7, 0x0051);
        const int pl30 = __byte_perm(xl7, xl7, 0x0062), pl31 = __byte_perm(xl7, xl7, 0x0073);
        const int ph0 = __byte_perm(xh0, xh0, 0x0040), ph1 = __byte_perm(xh0, xh0, 0x0051);
        const int ph2 = __byte_perm(xh0, xh0, 0x0062), ph3 = __byte_perm(xh0, xh0, 0x0073);
        const int ph4 = __byte_perm(xh1, xh1, 0x0040), ph5 = __byte_perm(xh1, xh1, 0x0051);
        const int ph6 = __byte_perm(xh1, xh1, 0x0062), ph7 = __byte_perm(xh1, xh1, 0x0073);
        const int ph8 = __byte_perm(xh2, xh2, 0x0040), ph9 = __byte_perm(xh2, xh2, 0x0051);
        const int ph10 = __byte_perm(xh2, xh2, 0x0062), ph11 = __byte_perm(xh2, xh2, 0x0073);
        const int ph12 = __byte_perm(xh3, xh3, 0x0040), ph13 = __byte_perm(xh3, xh3, 0x0051);
        const int ph14 = __byte_perm(xh3, xh3, 0x0062), ph15 = __byte_perm(xh3, xh3, 0x0073);
        const int ph16 = __byte_perm(xh4, xh4, 0x0040), ph17 = __byte_perm(xh4, xh4, 0x0051);
        const int ph18 = __byte_perm(xh4, xh4, 0x0062), ph19 = __byte_perm(xh4, xh4, 0x0073);
        const int ph20 = __byte_perm(xh5, xh5, 0x0040), ph21 = __byte_perm(xh5, xh5, 0x0051);
        const int ph22 = __byte_perm(xh5, xh5, 0x0062), ph23 = __byte_perm(xh5, xh5, 0x0073);
        const int ph24 = __byte_perm(xh6, xh6, 0x0040), ph25 = __byte_perm(xh6, xh6, 0x0051);
        const int ph26 = __byte_perm(xh6, xh6, 0x0062), ph27 = __byte_perm(xh6, xh6, 0x0073);
        const int ph28 = __byte_perm(xh7, xh7, 0x0040), ph29 = __byte_perm(xh7, xh7, 0x0051);
        const int ph30 = __byte_perm(xh7, xh7, 0x0062), ph31 = __byte_perm(xh7, xh7, 0x0073);
        for (int r = 0; r < cnt; ++r) {
            // the 4 lanes of one column own words 0..3; the other 7 columns of the warp read via
            // strides of 4 words, so the shared broadcast is conflict free
            const unsigned int* slots = &sw[(r * 34 + (lane >> 2) * 4) * 4 + lj];
            const unsigned int w0 = slots[0];
            const unsigned int w1 = slots[4];
            const unsigned int w2 = slots[8];
            const unsigned int w3 = slots[12];
            const float s = __half2float(ss[r]);
            int s0 = __dp4a(pl0, static_cast<int>(w0 & 0x0F0F0F0F), 0);
            s0 = __dp4a(pl1, static_cast<int>((w0 >> 4) & 0x0F0F0F0F), s0);
            s0 = __dp4a(pl2, static_cast<int>(w1 & 0x0F0F0F0F), s0);
            s0 = __dp4a(pl3, static_cast<int>((w1 >> 4) & 0x0F0F0F0F), s0);
            s0 = __dp4a(pl4, static_cast<int>(w2 & 0x0F0F0F0F), s0);
            s0 = __dp4a(pl5, static_cast<int>((w2 >> 4) & 0x0F0F0F0F), s0);
            s0 = __dp4a(pl6, static_cast<int>(w3 & 0x0F0F0F0F), s0);
            s0 = __dp4a(pl7, static_cast<int>((w3 >> 4) & 0x0F0F0F0F), s0);
            f0 += s * static_cast<float>(s0 - 1024);
            if (need_hi) {
                int t0 = __dp4a(ph0, static_cast<int>(w0 & 0x0F0F0F0F), 0);
                t0 = __dp4a(ph1, static_cast<int>((w0 >> 4) & 0x0F0F0F0F), t0);
                t0 = __dp4a(ph2, static_cast<int>(w1 & 0x0F0F0F0F), t0);
                t0 = __dp4a(ph3, static_cast<int>((w1 >> 4) & 0x0F0F0F0F), t0);
                t0 = __dp4a(ph4, static_cast<int>(w2 & 0x0F0F0F0F), t0);
                t0 = __dp4a(ph5, static_cast<int>((w2 >> 4) & 0x0F0F0F0F), t0);
                t0 = __dp4a(ph6, static_cast<int>(w3 & 0x0F0F0F0F), t0);
                t0 = __dp4a(ph7, static_cast<int>((w3 >> 4) & 0x0F0F0F0F), t0);
                f1 += s * static_cast<float>(t0 - 1024);
            }
        }
        __syncthreads();
    }

    if (valid) {
        if (rbase0 < m) y[static_cast<std::size_t>(rbase0) * n + c0 + col] = __float2half_rn(f0 * 0.125f);
        if (rbase1 < m) y[static_cast<std::size_t>(rbase1) * n + c0 + col] = __float2half_rn(f1 * 0.125f);
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    const dim3 grid((n + 4 * W4_COLS - 1) / (4 * W4_COLS), (m + W4_ROWS - 1) / W4_ROWS);
    w4a16_gemm_kernel<<<grid, W4_NT, 0, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
