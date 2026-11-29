
// W4A16 GEMM with tensor cores (wmma 16x16x16). Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
using namespace nvcuda;
#include <cstdint>

constexpr int W4_GROUP = 128;  // weights per scale along k

// ---------------------------------------------------------------- prepare ----
// Repack so a warp reads 32 neighbouring output columns of one k-word contiguously:
//   packed_w[(k/8)*n + c]   = qweight[c*(k/8) + w]    (word-major)
//   packed_s[(k/128)*n + c] = scales[c*(k/128) + g]   (group-major)
__global__ void w4_repack_kernel(const unsigned int* __restrict__ qw, unsigned int* __restrict__ pw,
                                 const __half* __restrict__ sc, __half* __restrict__ ps,
                                 int n, int kw, int kg) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n * kw) {
        int c = idx / kw, w = idx - c * kw;
        pw[(size_t)w * n + c] = qw[idx];
    }
    if (idx < n * kg) {
        int c = idx / kg, g = idx - c * kg;
        ps[(size_t)g * n + c] = sc[idx];
    }
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    const int kw = k / 8, kg = k / W4_GROUP;
    const int total = n * kw;
    const int threads = 256;
    w4_repack_kernel<<<(total + threads - 1) / threads, threads, 0, stream>>>(qweight, packed_w, scales, packed_s, n,
                                                                             kw, kg);
}

// ------------------------------------------------------------- main kernel ---
// Two packed bytes -> half2 of the small integers (nibble - 8), exact.
__device__ __forceinline__ __half2 w4_nib2h2(unsigned int v, unsigned int sel) {
    unsigned int t = __byte_perm(v, 0x64646464u, sel);
    __half2 h = *reinterpret_cast<__half2*>(&t);   // 1024 + nibble, exact
    return __hsub2(h, __float2half2_rn(1032.0f));  // nibble - 8, exact
}

// BM rows of x, BN output columns, BK k per stage, NW warps (BM/16 x BN/16 warp tiles).
template <int BM, int BN, int BK, int NW>
__device__ __forceinline__ void w4_wmma_body(const __half* __restrict__ x, const unsigned int* __restrict__ pw,
                                             const __half* __restrict__ ps, __half* __restrict__ y,
                                             int m, int n, int k, char* smem) {
    constexpr int BKP = BK + 8;   // halves per tile row (72 -> 16 B aligned rows, few bank conflicts)
    constexpr int MT = BM / 16;   // warp tiles along m
    constexpr int NTILE = BN / 16;
    constexpr int NT = NW * 32;
    constexpr int NCH = BK / 8;
    constexpr int NAPT = BM * NCH / NT;
    constexpr int NWPT = BN * BK / 8 / NT;
    static_assert(NW == MT * NTILE, "warp grid mismatch");

    __half* sA = reinterpret_cast<__half*>(smem);         // [BM][BKP]
    __half* sB = sA + (size_t)BM * BKP;                   // [BN][BKP]
    float* sC = reinterpret_cast<float*>(sB + (size_t)BN * BKP);  // [NW][16][16]

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int wm = warp % MT, wn = warp / MT;
    const int row0 = blockIdx.y * BM;
    const int col0 = blockIdx.x * BN;
    const int S = k / BK;

    nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> acc;
    nvcuda::wmma::fill_fragment(acc, 0.0f);

    for (int s = 0; s < S; ++s) {
        const int k0 = s * BK;
        const int g = k0 >> 7;  // scale group of this stage (BK <= 128 divides a group)
        __syncthreads();
        // ---- x tile ----
#pragma unroll
        for (int i = 0; i < NAPT; ++i) {
            const int c = tid + i * NT;
            const int r = c / NCH, jc = c % NCH;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (row0 + r < m) v = *reinterpret_cast<const uint4*>(x + (size_t)(row0 + r) * k + k0 + jc * 8);
            // the weight tile comes out of the nibble extraction in k order 0,2,1,3,4,6,5,7;
            // apply the same permutation to x so both operands agree (2 PRMTs per half pair)
            uint4 q;
            q.x = __byte_perm(v.x, v.y, 0x5410u);
            q.y = __byte_perm(v.x, v.y, 0x7632u);
            q.z = __byte_perm(v.z, v.w, 0x5410u);
            q.w = __byte_perm(v.z, v.w, 0x7632u);
            *reinterpret_cast<uint4*>(sA + (size_t)r * BKP + jc * 8) = q;
        }
        // ---- weight tile: dequantize and apply the group scale (exact small ints * fp16 scale) ----
#pragma unroll
        for (int i = 0; i < NWPT; ++i) {
            const int wi = tid + i * NT;
            const int jw = wi / BN, c = wi % BN;
            const unsigned int word = pw[(size_t)(k0 / 8 + jw) * n + col0 + c];
            const __half2 s2 = __half2half2(ps[(size_t)g * n + col0 + c]);
            const unsigned int lo = word & 0x0F0F0F0Fu, hi = (word >> 4) & 0x0F0F0F0Fu;
            __half2* d = reinterpret_cast<__half2*>(sB + (size_t)c * BKP + jw * 8);
            d[0] = __hmul2(w4_nib2h2(lo, 0x4140u), s2);
            d[1] = __hmul2(w4_nib2h2(hi, 0x4140u), s2);
            d[2] = __hmul2(w4_nib2h2(lo, 0x4342u), s2);
            d[3] = __hmul2(w4_nib2h2(hi, 0x4342u), s2);
        }
        __syncthreads();
        // ---- tensor core product ----
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __half, nvcuda::wmma::row_major> fa;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major> fb;
            nvcuda::wmma::load_matrix_sync(fa, sA + (size_t)(wm * 16) * BKP + kk * 16, BKP);
            nvcuda::wmma::load_matrix_sync(fb, sB + (size_t)(wn * 16) * BKP + kk * 16, BKP);
            nvcuda::wmma::mma_sync(acc, fa, fb, acc);
        }
    }

    // ---- store: fp32 accumulator -> shared, then coalesced half conversion ----
    nvcuda::wmma::store_matrix_sync(sC + (size_t)warp * 256, acc, 16, nvcuda::wmma::mem_row_major);
    __syncthreads();
    constexpr int NPAIR = BM * BN / 2;
#pragma unroll
    for (int i = tid; i < NPAIR; i += NT) {
        const int r = i / (BN / 2), c = 2 * (i % (BN / 2));
        const int wt = (c / 16) * MT + (r / 16);
        const float* base = sC + (size_t)wt * 256 + (r % 16) * 16 + (c % 16);
        const int rr = row0 + r;
        if (rr < m) {
            __half2 v = __floats2half2_rn(base[0], base[1]);
            *reinterpret_cast<unsigned int*>(y + (size_t)rr * n + col0 + c) = *reinterpret_cast<unsigned int*>(&v);
        }
    }
}

__global__ void w4a16_gemm_kernel(const __half* __restrict__ x, const unsigned int* __restrict__ pw,
                                  const __half* __restrict__ ps, __half* __restrict__ y,
                                  int m, int n, int k) {
    extern __shared__ char smem[];
    if (m <= 16)      w4_wmma_body<16, 64, 64, 4>(x, pw, ps, y, m, n, k, smem);
    else if (m <= 32) w4_wmma_body<32, 64, 64, 8>(x, pw, ps, y, m, n, k, smem);
    else              w4_wmma_body<64, 64, 64, 16>(x, pw, ps, y, m, n, k, smem);
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y,
                              int m, int n, int k, cudaStream_t stream) {
    int BM, BN, NW, nt, smem;
    if (m <= 16)      { BM = 16; BN = 64; NW = 4;  nt = 128; }
    else if (m <= 32) { BM = 32; BN = 64; NW = 8;  nt = 256; }
    else              { BM = 64; BN = 64; NW = 16; nt = 512; }
    smem = ((BM + BN) * 72) * 2 + NW * 256 * 4;
    dim3 grid(n / BN, (m + BM - 1) / BM);
    w4a16_gemm_kernel<<<grid, nt, smem, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
