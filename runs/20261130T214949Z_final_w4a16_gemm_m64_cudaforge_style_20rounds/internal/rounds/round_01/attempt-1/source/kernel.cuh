#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <mma.h>

using namespace nvcuda;

constexpr int W4_GROUP = 128;
constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 64;
constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;
constexpr int THREADS = 256;
constexpr int WARPS = 8;

__global__ void repack_w4a16_w_kernel(const unsigned int* __restrict__ qweight,
                                      unsigned int* __restrict__ packed_w,
                                      int n, int k) {
    int n_tile = blockIdx.x;
    int k_tile = blockIdx.y;
    int k_tiles = k / 64;
    int words_per_n = k / 8;
    for (int i = threadIdx.x; i < 64 * 8; i += blockDim.x) {
        int nl = i / 8;
        int wl = i % 8;
        int n_idx = n_tile * 64 + nl;
        int k_word = k_tile * 8 + wl;
        if (n_idx < n && k_word < words_per_n) {
            unsigned int val = qweight[(size_t)n_idx * words_per_n + k_word];
            size_t dst = ((size_t)n_tile * k_tiles + k_tile) * (64 * 8) + nl * 8 + wl;
            packed_w[dst] = val;
        }
    }
}

__global__ void repack_w4a16_s_kernel(const __half* __restrict__ scales,
                                      __half* __restrict__ packed_s,
                                      int n, int k) {
    int n_tile = blockIdx.x;
    int group = blockIdx.y;
    int groups = k / W4_GROUP;
    int n_idx = n_tile * 64 + threadIdx.x;
    if (n_idx < n && group < groups) {
        __half val = scales[(size_t)n_idx * groups + group];
        size_t dst = ((size_t)n_tile * groups + group) * 64 + threadIdx.x;
        packed_s[dst] = val;
    }
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales,
                                  unsigned int* packed_w, __half* packed_s,
                                  int n, int k, cudaStream_t stream) {
    int n_tiles = n / 64;
    int k_tiles = k / 64;
    int groups = k / W4_GROUP;
    dim3 grid_w(n_tiles, k_tiles);
    repack_w4a16_w_kernel<<<grid_w, 256, 0, stream>>>(qweight, packed_w, n, k);
    dim3 grid_s(n_tiles, groups);
    repack_w4a16_s_kernel<<<grid_s, 64, 0, stream>>>(scales, packed_s, n, k);
}

__global__ void w4a16_gemm_kernel(const __half* __restrict__ x,
                                  const unsigned int* __restrict__ packed_w,
                                  const __half* __restrict__ packed_s,
                                  __half* __restrict__ y,
                                  int m, int n, int k) {
    const int n_tile = blockIdx.x;
    const int m_tile_block = blockIdx.y;
    const int n0 = n_tile * BN;
    const int m0 = m_tile_block * BM;
    const int k_tiles = k / BK;
    const int groups = k / W4_GROUP;
    const int warp_id = threadIdx.x / 32;
    const int m_warp = warp_id % 4;
    const int n_pair = warp_id / 4;

    __shared__ __align__(32) unsigned char smem[BM * (BK + 8) * sizeof(__half) +
                                                 BN * (BK + 8) * sizeof(__half)];
    __half (*As)[BK + 8] = reinterpret_cast<__half (*)[BK + 8]>(smem);
    __half (*Bs)[BK + 8] = reinterpret_cast<__half (*)[BK + 8]>(
        smem + BM * (BK + 8) * sizeof(__half));

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

    const int vec_per_row = BK / 8;
    const int total_vec = BM * vec_per_row;

    for (int k_iter = 0; k_iter < k_tiles; ++k_iter) {
        const int k0 = k_iter * BK;

        for (int i = threadIdx.x; i < total_vec; i += blockDim.x) {
            int row = i / vec_per_row;
            int v = i % vec_per_row;
            int col = v * 8;
            int gm = m0 + row;
            int4 val;
            if (gm < m) {
                const int4* src = reinterpret_cast<const int4*>(
                    x + (size_t)gm * k + k0 + col);
                val = *src;
            } else {
                val = make_int4(0, 0, 0, 0);
            }
            *reinterpret_cast<int4*>(&As[row][col]) = val;
        }

        const size_t w_base = ((size_t)n_tile * k_tiles + k_iter) * (BN * 8);
        const int scale_group = k0 / W4_GROUP;
        const size_t s_base = ((size_t)n_tile * groups + scale_group) * BN;
        for (int i = threadIdx.x; i < BN * 8; i += blockDim.x) {
            int nl = i / 8;
            int wl = i % 8;
            unsigned int packed = packed_w[w_base + i];
            __half scale_h = packed_s[s_base + nl];
            __half2 scale2 = __halves2half2(scale_h, scale_h);
            #pragma unroll
            for (int j = 0; j < 8; j += 2) {
                int nib0 = (packed >> (4 * j)) & 0xF;
                int nib1 = (packed >> (4 * (j + 1))) & 0xF;
                __half2 v = __floats2half2_rn((float)(nib0 - 8), (float)(nib1 - 8));
                __half2 w = __hmul2(v, scale2);
                *reinterpret_cast<__half2*>(&Bs[nl][wl * 8 + j]) = w;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < BK; kk += WMMA_K) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag0;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag1;
            wmma::load_matrix_sync(a_frag, &As[m_warp * 16][kk], BK + 8);
            int n_start0 = n_pair * 32;
            int n_start1 = n_start0 + 16;
            wmma::load_matrix_sync(b_frag0, &Bs[n_start0][kk], BK + 8);
            wmma::load_matrix_sync(b_frag1, &Bs[n_start1][kk], BK + 8);
            wmma::mma_sync(acc0, a_frag, b_frag0, acc0);
            wmma::mma_sync(acc1, a_frag, b_frag1, acc1);
        }
        __syncthreads();
    }

    float (*Cs)[BN] = reinterpret_cast<float (*)[BN]>(smem);
    int n_start0 = n_pair * 32;
    int n_start1 = n_start0 + 16;
    wmma::store_matrix_sync(&Cs[m_warp * 16][n_start0], acc0, BN, wmma::mem_row_major);
    wmma::store_matrix_sync(&Cs[m_warp * 16][n_start1], acc1, BN, wmma::mem_row_major);
    __syncthreads();

    const int total_pairs = BM * BN / 2;
    for (int p = threadIdx.x; p < total_pairs; p += blockDim.x) {
        int i = p * 2;
        int row = i / BN;
        int col = i % BN;
        int gm = m0 + row;
        int gn = n0 + col;
        if (gm < m && gn < n) {
            float f0 = Cs[row][col];
            float f1 = Cs[row][col + 1];
            __half2 h = __floats2half2_rn(f0, f1);
            *reinterpret_cast<__half2*>(&y[(size_t)gm * n + gn]) = h;
        }
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w,
                              const __half* packed_s, __half* y, int m, int n, int k,
                              cudaStream_t stream) {
    dim3 grid((n + BN - 1) / BN, (m + BM - 1) / BM);
    w4a16_gemm_kernel<<<grid, THREADS, 0, stream>>>(x, packed_w, packed_s, y, m, n, k);
}
