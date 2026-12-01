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
constexpr int SPLIT_K = 4;

inline float*& get_partial_ptr() {
    static float* ptr = nullptr;
    return ptr;
}

inline size_t& get_partial_capacity() {
    static size_t cap = 0;
    return cap;
}

inline void ensure_partial(size_t bytes) {
    float*& ptr = get_partial_ptr();
    size_t& cap = get_partial_capacity();
    if (cap < bytes) {
        if (ptr) {
            cudaFree(ptr);
        }
        cudaMalloc(reinterpret_cast<void**>(&ptr), bytes);
        cap = bytes;
    }
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void issue_tile_loads(
    const __half* __restrict__ x,
    const unsigned int* __restrict__ packed_w,
    __half (*As_stage)[BK + 8],
    unsigned int* __restrict__ Wraw_stage,
    int m, int k,
    int n_tile, int m_tile, int k_iter,
    int n_tiles)
{
    const int m0 = m_tile * BM;
    const int k0 = k_iter * BK;
    const int vec_per_row = BK / 8;
    const int total_vec = BM * vec_per_row;

    for (int i = threadIdx.x; i < total_vec; i += THREADS) {
        int row = i / vec_per_row;
        int v = i % vec_per_row;
        int col = v * 8;
        int gm = m0 + row;
        if (gm < m) {
            const int4* src = reinterpret_cast<const int4*>(x + (size_t)gm * k + k0 + col);
            cp_async_16(&As_stage[row][col], src);
        } else {
            *reinterpret_cast<int4*>(&As_stage[row][col]) = make_int4(0, 0, 0, 0);
        }
    }

    const size_t w_base = ((size_t)k_iter * n_tiles + n_tile) * (BN * 8);
    const int w_vec = BN * 8 / 4;
    for (int i = threadIdx.x; i < w_vec; i += THREADS) {
        int idx = i * 4;
        cp_async_16(&Wraw_stage[idx], packed_w + w_base + idx);
    }
}

__device__ __forceinline__ void unpack_weights_to_bs(
    const unsigned int* __restrict__ Wraw,
    __half (*Bs)[BK + 8],
    const __half* __restrict__ packed_s,
    int n_tile,
    int scale_group,
    int n_tiles)
{
    const size_t s_base = ((size_t)scale_group * n_tiles + n_tile) * BN;
    for (int i = threadIdx.x; i < BN * 8; i += THREADS) {
        int nl = i / 8;
        int wl = i % 8;
        unsigned int packed = Wraw[i];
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
}

__global__ void repack_w4a16_w_kernel(const unsigned int* __restrict__ qweight,
                                      unsigned int* __restrict__ packed_w,
                                      int n, int k, int n_tiles) {
    int n_tile = blockIdx.x;
    int k_tile = blockIdx.y;
    int words_per_n = k / 8;
    for (int i = threadIdx.x; i < 64 * 8; i += blockDim.x) {
        int nl = i / 8;
        int wl = i % 8;
        int n_idx = n_tile * 64 + nl;
        int k_word = k_tile * 8 + wl;
        if (n_idx < n && k_word < words_per_n) {
            unsigned int val = qweight[(size_t)n_idx * words_per_n + k_word];
            size_t dst = ((size_t)k_tile * n_tiles + n_tile) * (64 * 8) + nl * 8 + wl;
            packed_w[dst] = val;
        }
    }
}

__global__ void repack_w4a16_s_kernel(const __half* __restrict__ scales,
                                      __half* __restrict__ packed_s,
                                      int n, int k, int n_tiles) {
    int n_tile = blockIdx.x;
    int group = blockIdx.y;
    int groups = k / W4_GROUP;
    int n_idx = n_tile * 64 + threadIdx.x;
    if (n_idx < n && group < groups) {
        __half val = scales[(size_t)n_idx * groups + group];
        size_t dst = ((size_t)group * n_tiles + n_tile) * 64 + threadIdx.x;
        packed_s[dst] = val;
    }
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales,
                                  unsigned int* packed_w, __half* packed_s,
                                  int n, int k, cudaStream_t stream) {
    int n_tiles = (n + BN - 1) / BN;
    int k_tiles = k / BK;
    int groups = k / W4_GROUP;
    dim3 grid_w(n_tiles, k_tiles);
    repack_w4a16_w_kernel<<<grid_w, 256, 0, stream>>>(qweight, packed_w, n, k, n_tiles);
    dim3 grid_s(n_tiles, groups);
    repack_w4a16_s_kernel<<<grid_s, 64, 0, stream>>>(scales, packed_s, n, k, n_tiles);

    int n_tiles_alloc = (n + BN - 1) / BN;
    int m_tiles_alloc = 1;
    size_t bytes = (size_t)SPLIT_K * m_tiles_alloc * n_tiles_alloc * BM * BN * sizeof(float);
    ensure_partial(bytes);
}

__global__ void w4a16_gemm_kernel(const __half* __restrict__ x,
                                  const unsigned int* __restrict__ packed_w,
                                  const __half* __restrict__ packed_s,
                                  float* __restrict__ partial,
                                  int m, int n, int k) {
    const int n_tile = blockIdx.x;
    const int m_tile = blockIdx.y;
    const int split = blockIdx.z;
    const int n_tiles = (n + BN - 1) / BN;
    const int m_tiles = (m + BM - 1) / BM;

    const int k_per_split = k / SPLIT_K;
    const int k_start = split * k_per_split;
    const int k_end = (split == SPLIT_K - 1) ? k : (split + 1) * k_per_split;
    const int k_iter_start = k_start / BK;
    const int k_iter_end = k_end / BK;

    const int warp_id = threadIdx.x / 32;
    const int m_warp = warp_id % 4;
    const int n_pair = warp_id / 4;
    const int n_start0 = n_pair * 32;
    const int n_start1 = n_start0 + 16;

    __shared__ __align__(16) __half As[2][BM][BK + 8];
    __shared__ __align__(16) unsigned int Wraw[2][BN * 8];
    __shared__ __align__(16) __half Bs[BN][BK + 8];

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

    issue_tile_loads(x, packed_w, As[0], Wraw[0], m, k, n_tile, m_tile, k_iter_start, n_tiles);
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();
    {
        int scale_group = (k_iter_start * BK) / W4_GROUP;
        unpack_weights_to_bs(Wraw[0], Bs, packed_s, n_tile, scale_group, n_tiles);
    }
    __syncthreads();

    for (int k_iter = k_iter_start; k_iter < k_iter_end; ++k_iter) {
        const int curr = (k_iter - k_iter_start) & 1;
        const int next = curr ^ 1;
        const bool has_next = (k_iter + 1 < k_iter_end);

        if (has_next) {
            issue_tile_loads(x, packed_w, As[next], Wraw[next], m, k, n_tile, m_tile, k_iter + 1, n_tiles);
            cp_async_commit();
        }

        #pragma unroll
        for (int kk = 0; kk < BK; kk += WMMA_K) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag0;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag1;
            wmma::load_matrix_sync(a_frag, &As[curr][m_warp * 16][kk], BK + 8);
            wmma::load_matrix_sync(b_frag0, &Bs[n_start0][kk], BK + 8);
            wmma::load_matrix_sync(b_frag1, &Bs[n_start1][kk], BK + 8);
            wmma::mma_sync(acc0, a_frag, b_frag0, acc0);
            wmma::mma_sync(acc1, a_frag, b_frag1, acc1);
        }

        if (has_next) {
            cp_async_wait_all();
            __syncthreads();
            int next_scale_group = ((k_iter + 1) * BK) / W4_GROUP;
            unpack_weights_to_bs(Wraw[next], Bs, packed_s, n_tile, next_scale_group, n_tiles);
            __syncthreads();
        }
    }

    __syncthreads();
    float (*Cs)[BN] = reinterpret_cast<float (*)[BN]>(&As[0][0][0]);
    wmma::store_matrix_sync(&Cs[m_warp * 16][n_start0], acc0, BN, wmma::mem_row_major);
    wmma::store_matrix_sync(&Cs[m_warp * 16][n_start1], acc1, BN, wmma::mem_row_major);
    __syncthreads();

    size_t tile_idx = (size_t)m_tile * n_tiles + n_tile;
    size_t base = ((size_t)split * (m_tiles * n_tiles) + tile_idx) * (BM * BN);
    const int total_float4 = BM * BN / 4;
    for (int i = threadIdx.x; i < total_float4; i += THREADS) {
        int idx = i * 4;
        int row = idx / BN;
        int col = idx % BN;
        float4 v = *reinterpret_cast<float4*>(&Cs[row][col]);
        *reinterpret_cast<float4*>(&partial[base + row * BN + col]) = v;
    }
}

__global__ void w4a16_reduce_kernel(const float* __restrict__ partial,
                                    __half* __restrict__ y,
                                    int m, int n) {
    const int n_tile = blockIdx.x;
    const int m_tile = blockIdx.y;
    const int n_tiles = (n + BN - 1) / BN;
    const int m_tiles = (m + BM - 1) / BM;
    const int n0 = n_tile * BN;
    const int m0 = m_tile * BM;

    size_t tile_idx = (size_t)m_tile * n_tiles + n_tile;
    size_t total_tiles = (size_t)m_tiles * n_tiles;
    const int tile_elems = BM * BN;
    const int total_pairs = BM * BN / 2;

    for (int p = threadIdx.x; p < total_pairs; p += blockDim.x) {
        int i = p * 2;
        int row = i / BN;
        int col = i % BN;
        float2 sum = make_float2(0.0f, 0.0f);
        #pragma unroll
        for (int s = 0; s < SPLIT_K; ++s) {
            const float2* ptr = reinterpret_cast<const float2*>(
                partial + (size_t)s * total_tiles * tile_elems +
                tile_idx * tile_elems + row * BN + col);
            float2 v = *ptr;
            sum.x += v.x;
            sum.y += v.y;
        }
        int gm = m0 + row;
        int gn = n0 + col;
        if (gm < m) {
            if (gn + 1 < n) {
                __half2 h = __floats2half2_rn(sum.x, sum.y);
                *reinterpret_cast<__half2*>(&y[(size_t)gm * n + gn]) = h;
            } else if (gn < n) {
                y[(size_t)gm * n + gn] = __float2half_rn(sum.x);
            }
        }
    }
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w,
                              const __half* packed_s, __half* y, int m, int n, int k,
                              cudaStream_t stream) {
    int n_tiles = (n + BN - 1) / BN;
    int m_tiles = (m + BM - 1) / BM;
    size_t bytes = (size_t)SPLIT_K * m_tiles * n_tiles * BM * BN * sizeof(float);
    ensure_partial(bytes);

    dim3 grid(n_tiles, m_tiles, SPLIT_K);
    w4a16_gemm_kernel<<<grid, THREADS, 0, stream>>>(
        x, packed_w, packed_s, get_partial_ptr(), m, n, k);

    dim3 reduce_grid(n_tiles, m_tiles);
    w4a16_reduce_kernel<<<reduce_grid, 256, 0, stream>>>(
        get_partial_ptr(), y, m, n);
}
