// W4A16 GEMM: y[m][n] = x[m][k] (FP16) * W[n][k] (int4, one FP16 scale per 128 weights), FP16 out.
//
// The seed kernel gave one thread per output column: the lanes of a warp walked packed_w 512 B
// apart (uncoalesced) and every weight word cost 8 scalar 16-bit loads (unvectorized).  Same math,
// different data movement:
//  * Uncoalesced access: in a staging pass a warp reads the full 16-byte slots of 8 neighbouring
//    columns of one 128-weight step at a time (contiguous, aligned), the block copies them out of
//    shared memory into per-column code words, and each thread then uses the 4 B of its own
//    column.  The x operand is transposed once per launch into int4 pixels (one per (row, 4
//    consecutive k)) so that the shared x tile is filled with 16-byte copies.
//  * Unvectorized loads: the staging reads, the x staging and the x decode all move 16 B per
//    instruction (uint4 / __half2 pairs), and __dp4a turns the 4-byte weight codes into four
//    products at once instead of eight scalar half conversions.
//  * Exact integer arithmetic: x is on the 1/16 grid in [-1,1], so it is kept as 2x+1 in [-1,31]
//    (5 bits) and each weight byte holds the unsigned 5-bit value 2*code (bit 0 clear).  Then
//        sum_k 2*x*w = sum_k (2x+1)*(2c) - 15*sum_k x
//    which is exact for codes 0..15 (-8..7 after the offset); only the final store rounds.
//
// Mapping: 256 columns per block (thread == column) x 32 rows; lane l of warp w owns column
// c0+32w+l and keeps two accumulators (rows 2r and 2r+1 with r = l%16).  Shared memory: 32 KB of
// staged 16 B weight slots, 8 KB of code words and 4 KB of scales.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

constexpr int W4_GROUP = 128;   // weights per scale along k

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

// packed_w keeps the [n][k/8] word order of qweight (staging is coalesced already) and packed_s
// keeps the [n][k/128] scale order; nothing here depends on x.
inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    cudaMemcpyAsync(packed_w, qweight, static_cast<std::size_t>(n) * (k / 8) * sizeof(unsigned int),
                    cudaMemcpyDeviceToDevice, stream);
    cudaMemcpyAsync(packed_s, scales, static_cast<std::size_t>(n) * (k / W4_GROUP) * sizeof(__half),
                    cudaMemcpyDeviceToDevice, stream);
}

// x -> one int4 pixel per (row, 4 consecutive k): byte m = 2*x(4p+m) + 1, exact on the 1/16 grid.
__global__ void w4a16_decode_x_kernel(const __half* __restrict__ x, int4* __restrict__ xt, int m, int k) {
    const int per_row = k / 4;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= m * per_row) return;
    const int r = idx / per_row;
    const int p = idx - r * per_row;
    const __half* xr = x + static_cast<std::size_t>(r) * k + 4 * p;
    const __half2 h01 = *reinterpret_cast<const __half2*>(xr);
    const __half2 h23 = *reinterpret_cast<const __half2*>(xr + 2);
    const int v0 = __half2int_rn(__low2half(h01)) * 2 + 1;
    const int v1 = __half2int_rn(__high2half(h01)) * 2 + 1;
    const int v2 = __half2int_rn(__low2half(h23)) * 2 + 1;
    const int v3 = __half2int_rn(__high2half(h23)) * 2 + 1;
    xt[static_cast<std::size_t>(r) * per_row + p] = make_int4(v0 | (v1 << 8), v2 | (v3 << 8), 0, 0);
}

// ---------------- main GEMM ----------------
constexpr int W4_COLS = 256;    // columns (= threads) per block
constexpr int W4_ROWS = 32;     // rows per block
constexpr int W4_STEPS = 8;     // 128-weight steps staged per pass
constexpr int W4_STAGE = 4;     // staging groups of 8 columns per pass

// Odd weights of a k-quad sit one byte after the even ones in the packed word, so each weight byte
// of (word a, weight 2(4q+f)+1) is byte 7-2f of w4_hi(word a, word a-1).
__device__ __forceinline__ unsigned int w4_hi(unsigned int a, unsigned int b) {
    return __byte_perm(a, b, 0x7651);
}
// 2*code of the four odd weights of word a, one 8-bit field each (needs word a-1, 0 for a = 0)
__device__ __forceinline__ unsigned int w4_codes(unsigned int a, unsigned int b) {
    return __byte_perm(w4_hi(a, b), 0u, 0x6420);
}
// packed odd-weight codes of the four k of this thread's dword half, 8 bits per k
__device__ __forceinline__ unsigned int w4_pack(const unsigned int4 v, const int kd) {
    const unsigned int w[4] = {v.x, v.y, v.z, v.w};
    unsigned int packed = 0;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int a = 7 - 4 * kd - q;
        const unsigned int w0 = w[a >> 2];
        const unsigned int nxt = (a & 3) == 0 ? 0u : w[(a >> 2) - 1];
        packed |= ((w4_codes(nxt, w0) >> 8) & 0x01010101u) << (8 * q);
    }
    return packed;
}
// x pixel halves -> 8-bit codes, as __dp4a operands
__device__ __forceinline__ unsigned int w4_xlo(const int4 a) {
    return static_cast<unsigned int>(a.x) | (static_cast<unsigned int>(a.y) << 8);
}
__device__ __forceinline__ unsigned int w4_xhi(const int4 a) {
    return static_cast<unsigned int>(a.z) | (static_cast<unsigned int>(a.w) << 8);
}

__global__ void __launch_bounds__(W4_COLS)
w4a16_gemm_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ qword,
                  const __half* __restrict__ scales, __half* __restrict__ y, const int4* __restrict__ xt,
                  int m, int n, int k) {
    __shared__ int4 xs[W4_ROWS][4];                        // 2 KB x tile, pixel per (row, quad)
    __shared__ unsigned int4 st[W4_STEPS][W4_STAGE * 8];   // staged 16 B weight slots (32 KB)
    __shared__ unsigned int ws[W4_STEPS][W4_COLS];         // odd-weight codes, thread == column
    __shared__ unsigned short sc[W4_STEPS][W4_COLS];       // this column's scale of each step

    const int nw = k / 8;
    const int nps = k / W4_GROUP;
    const int per_row = k / 4;
    const int c0 = blockIdx.x * W4_COLS;
    const int r0 = blockIdx.y * W4_ROWS;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int col = c0 + tid;
    const int rows = min(W4_ROWS, m - r0);
    const int rl = lane & 15;                        // row pair
    const int kq = (tid >> 4) & 1;                   // pixel pair .x/.y (0) or .z/.w (1)
    const int kd = (tid >> 5) & 1;                   // dword half of the odd-weight codes
    const int sxr = tid >> 4;                        // 16 threads per x row
    const int sxh = tid & 15;

    float acc[2];
    acc[0] = 0.f;
    acc[1] = 0.f;
    int nob = 0;                                     // first-step second-dword code sum (x-only)
    unsigned int sbits = 0;                          // two step scales of the column as a dword

    const int passes = nps / W4_STEPS;
    for (int pass = 0; pass < passes; ++pass) {
        // -------- coalesced staging of this pass: 16 B slots of 8 columns per 128-weight step --------
        if (warp < W4_STAGE) {
            const int cc = c0 + warp * 8 + lane;
            const unsigned int* src = qword + static_cast<std::size_t>(cc) * nw;
#pragma unroll
            for (int gg = 0; gg < W4_STEPS; ++gg)
                st[gg][warp * 8 + lane] =
                    __ldg(reinterpret_cast<const unsigned int4*>(src + (pass * W4_STEPS + gg) * 16));
        } else {
            const int gpq = warp - W4_STAGE;
#pragma unroll
            for (int gg = 0; gg < W4_STEPS; ++gg) {
                const unsigned int4 v = st[gg][gpq * 8 + (lane >> 2)];
                ws[gg][gpq * 8 + (lane >> 2)] = w4_pack(v, kd);
            }
        }
        // stage this block's scales for the 8 steps (one half per thread, lane-coalesced)
        {
            const int gq = tid >> 6;                 // 0..3
            const int q = tid & 63;                  // 64 columns x 2 steps
            const int cc = c0 + gq * 64 + (q >> 1);
            const int gg = (q & 1) * 4 + gq;         // steps gq and gq + 4 of this pass
            sc[gg][gq * 64 + (q >> 1)] = __half_as_ushort(
                __ldg(scales + static_cast<std::size_t>(cc) * nps + pass * W4_STEPS + gg));
        }
        __syncthreads();

#pragma unroll 1
        for (int gg = 0; gg < W4_STEPS; ++gg) {
            const int g = pass * W4_STEPS + gg;
            if (sxr < rows) xs[sxr][sxh] = xt[static_cast<std::size_t>(r0 + sxr) * per_row + g * 4 + sxh];
            if (sxr + 16 < rows)
                xs[sxr + 16][sxh] = xt[static_cast<std::size_t>(r0 + sxr + 16) * per_row + g * 4 + sxh];
            __syncthreads();
            const unsigned int codes = ws[gg][tid];
            const unsigned int od0 = (codes >> (8 + 8 * kd)) & 0x01010101u;
            const unsigned int od1 = (codes >> (16 + 8 * kd)) & 0x01010101u;
            // rows 2rl (accumulator 0) and 2rl+1 (accumulator 1); rows < 32 truncate the tile
            if (2 * rl < rows) {
                const unsigned int v0 = w4_xlo(xs[2 * rl][2 * kq]);
                const unsigned int v1 = w4_xhi(xs[2 * rl][2 * kq]);
                const unsigned int v2 = w4_xlo(xs[2 * rl][2 * kq + 1]);
                const unsigned int v3 = w4_xhi(xs[2 * rl][2 * kq + 1]);
                acc[0] += static_cast<float>(__dp4a(static_cast<int>(v0), static_cast<int>(od0), 0));
                acc[0] += static_cast<float>(__dp4a(static_cast<int>(v1), static_cast<int>(od1), 0));
                acc[0] += static_cast<float>(__dp4a(static_cast<int>(v2), static_cast<int>(od0), 0));
                acc[0] += static_cast<float>(__dp4a(static_cast<int>(v3), static_cast<int>(od1), 0));
                if (gg == 0)
                    nob += 15 * (static_cast<int>(v0 & 0x0F0F0F0Fu) + static_cast<int>(v2 & 0x0F0F0F0Fu));
            }
            if (2 * rl + 1 < rows) {
                const unsigned int v0 = w4_xlo(xs[2 * rl + 1][2 * kq]);
                const unsigned int v1 = w4_xhi(xs[2 * rl + 1][2 * kq]);
                const unsigned int v2 = w4_xlo(xs[2 * rl + 1][2 * kq + 1]);
                const unsigned int v3 = w4_xhi(xs[2 * rl + 1][2 * kq + 1]);
                acc[1] += static_cast<float>(__dp4a(static_cast<int>(v0), static_cast<int>(od0), 0));
                acc[1] += static_cast<float>(__dp4a(static_cast<int>(v1), static_cast<int>(od1), 0));
                acc[1] += static_cast<float>(__dp4a(static_cast<int>(v2), static_cast<int>(od0), 0));
                acc[1] += static_cast<float>(__dp4a(static_cast<int>(v3), static_cast<int>(od1), 0));
            }
            __syncthreads();
        }
        if (pass == 0) sbits = static_cast<unsigned int>(sc[0][tid]) | (static_cast<unsigned int>(sc[1][tid]) << 16);
    }

    // k not a multiple of 1024: the remaining steps are contracted without staging
    for (int g = passes * W4_STEPS; g < nps; ++g) {
        const unsigned int4 v =
            __ldg(reinterpret_cast<const unsigned int4*>(qword + static_cast<std::size_t>(col) * nw + g * 16));
        const unsigned int packed = w4_pack(v, kd);
        const unsigned int od0 = (packed >> (8 + 8 * kd)) & 0x01010101u;
        const unsigned int od1 = (packed >> (16 + 8 * kd)) & 0x01010101u;
        if (2 * rl < rows) {
            const int4 p0 = __ldg(xt + static_cast<std::size_t>(r0 + 2 * rl) * per_row + g * 4 + 2 * kq);
            const int4 p1 = __ldg(xt + static_cast<std::size_t>(r0 + 2 * rl) * per_row + g * 4 + 2 * kq + 1);
            const unsigned int v0 = w4_xlo(p0);
            const unsigned int v1 = w4_xhi(p0);
            const unsigned int v2 = w4_xlo(p1);
            const unsigned int v3 = w4_xhi(p1);
            acc[0] += static_cast<float>(__dp4a(static_cast<int>(v0), static_cast<int>(od0), 0));
            acc[0] += static_cast<float>(__dp4a(static_cast<int>(v1), static_cast<int>(od1), 0));
            acc[0] += static_cast<float>(__dp4a(static_cast<int>(v2), static_cast<int>(od0), 0));
            acc[0] += static_cast<float>(__dp4a(static_cast<int>(v3), static_cast<int>(od1), 0));
        }
        if (2 * rl + 1 < rows) {
            const int4 p0 = __ldg(xt + static_cast<std::size_t>(r0 + 2 * rl + 1) * per_row + g * 4 + 2 * kq);
            const int4 p1 = __ldg(xt + static_cast<std::size_t>(r0 + 2 * rl + 1) * per_row + g * 4 + 2 * kq + 1);
            const unsigned int v0 = w4_xlo(p0);
            const unsigned int v1 = w4_xhi(p0);
            const unsigned int v2 = w4_xlo(p1);
            const unsigned int v3 = w4_xhi(p1);
            acc[1] += static_cast<float>(__dp4a(static_cast<int>(v0), static_cast<int>(od0), 0));
            acc[1] += static_cast<float>(__dp4a(static_cast<int>(v1), static_cast<int>(od1), 0));
            acc[1] += static_cast<float>(__dp4a(static_cast<int>(v2), static_cast<int>(od0), 0));
            acc[1] += static_cast<float>(__dp4a(static_cast<int>(v3), static_cast<int>(od1), 0));
        }
    }

    // one FP16 rounding per output element (the sum over k is exact: integers over 32)
    if (col >= n) return;
    {
        const float e = __half2float(*reinterpret_cast<const __half*>(&sbits));
        const float o = __half2float(*(reinterpret_cast<const __half*>(&sbits) + 1));
        __half* yp = y + static_cast<std::size_t>(r0) * n + col;
        if (2 * rl < rows) yp[0] = __float2half_rn((acc[0] - static_cast<float>(nob)) * e);
        if (2 * rl + 1 < rows) yp[static_cast<std::size_t>(n)] = __float2half_rn(acc[1] * o);
    }
    (void)x;
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    int4* scratch = reinterpret_cast<int4*>(w4a16_scratch(static_cast<std::size_t>(64) * (k / 4) * sizeof(int4) + 16));
    w4a16_decode_x_kernel<<<(m * (k / 4) + 255) / 256, 256, 0, stream>>>(x, scratch, m, k);
    const dim3 grid((n + W4_COLS - 1) / W4_COLS, (m + W4_ROWS - 1) / W4_ROWS);
    w4a16_gemm_kernel<<<grid, W4_COLS, 0, stream>>>(x, packed_w, packed_s, y, scratch, m, n, k);
}
