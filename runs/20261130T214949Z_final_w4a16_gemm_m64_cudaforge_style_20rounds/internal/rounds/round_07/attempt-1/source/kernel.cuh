#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <mma.h>

using namespace nvcuda;

constexpr int W4_GROUP = 128;
constexpr int BM = 64;
constexpr int BN = 128;
constexpr int BK = 32;
constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;
constexpr int THREADS = 256;
constexpr int PRODUCER_THREADS = 64;
constexpr int CONSUMER_WARPS = 6;
constexpr int STAGES = 3;
constexpr int SPLIT_K = 4;
constexpr int W_WORDS_PER_ROW = BK / 8;
constexpr int K_ITERS_PER_GROUP = W4_GROUP / BK;

constexpr int AS_STAGE_BYTES = BM * (BK + 8) * (int)sizeof(__half);
constexpr int BS_STAGE_BYTES = BN * (BK + 8) * (int)sizeof(__half);
constexpr int AS_TOTAL_BYTES = AS_STAGE_BYTES * STAGES;
constexpr int BS_TOTAL_BYTES = BS_STAGE_BYTES * STAGES;
constexpr int MAIN_BYTES = AS_TOTAL_BYTES + BS_TOTAL_BYTES;
constexpr int CS_BYTES = BM * BN * (int)sizeof(float);
constexpr int SMEM_BYTES = MAIN_BYTES > CS_BYTES ? MAIN_BYTES : CS_BYTES;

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

__device__ __forceinline__ void mbarrier_init(uint64_t* bar, uint32_t count) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile("mbarrier.init.shared.b64 [%0], %1;\n" :: "r"(addr), "r"(count));
}

__device__ __forceinline__ void mbarrier_arrive(uint64_t* bar) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];\n" :: "r"(addr) : "memory");
}

__device__ __forceinline__ void mbarrier_wait(uint64_t* bar, uint32_t phase) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
    asm volatile(
        "{\n"
        ".reg .pred P;\n"
        "LAB_WAIT_%=:\n"
        "mbarrier.try_wait.parity.shared.b64 P, [%0], %1;\n"
        "@P bra DONE_%=;\n"
        "bra LAB_WAIT_%=;\n"
        "DONE_%=:\n"
        "}\n"
        :: "r"(addr), "r"(phase) : "memory");
}

__global__ void repack_w4a16_w_kernel(const unsigned int* __restrict__ qweight,
                                      unsigned int* __restrict__ packed_w,
                                      int n, int k, int n_tiles) {
    int n_tile = blockIdx.x;
    int k_iter = blockIdx.y;
    int row = threadIdx.x;
    int n_idx = n_tile * BN + row;
    int words_per_row = k / 8;
    int src_base = n_idx * words_per_row + k_iter * (BK / 8);
    int dst_base = ((n_tile * (k / BK) + k_iter) * BN + row) * (BK / 8);
    #pragma unroll
    for (int w = 0; w < BK / 8; ++w) {
        packed_w[dst_base + w] = qweight[src_base + w];
    }
}

__global__ void repack_w4a16_s_kernel(const __half* __restrict__ scales,
                                      __half* __restrict__ packed_s,
                                      int n, int k, int n_tiles) {
    int n_tile = blockIdx.x;
    int group = blockIdx.y;
    int row = threadIdx.x;
    int n_idx = n_tile * BN + row;
    int groups = k / W4_GROUP;
    __half val = __float2half(0.0f);
    if (n_idx < n && group < groups) {
        val = scales[(size_t)n_idx * groups + group];
    }
    size_t dst = ((size_t)group * n_tiles + n_tile) * BN + row;
    packed_s[dst] = val;
}

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales,
                                  unsigned int* packed_w, __half* packed_s,
                                  int n, int k, cudaStream_t stream) {
    int n_tiles = (n + BN - 1) / BN;
    int k_iters = k / BK;
    int groups = k / W4_GROUP;

    dim3 grid_w(n_tiles, k_iters);
    repack_w4a16_w_kernel<<<grid_w, BN, 0, stream>>>(qweight, packed_w, n, k, n_tiles);

    dim3 grid_s(n_tiles, groups);
    repack_w4a16_s_kernel<<<grid_s, BN, 0, stream>>>(scales, packed_s, n, k, n_tiles);

    int n_tiles_alloc = (n + BN - 1) / BN;
    int m_tiles_alloc = 1;
    size_t bytes = (size_t)SPLIT_K * m_tiles_alloc * n_tiles_alloc * BM * BN * sizeof(float);
    ensure_partial(bytes);
}

__global__ __launch_bounds__(THREADS, 2)
void w4a16_gemm_kernel(const __half* __restrict__ x,
                       const unsigned int* __restrict__ packed_w,
                       const __half* __restrict__ packed_s,
                       float* __restrict__ partial,
                       int m, int n, int k) {
    const int n_tile = blockIdx.x;
    const int m_tile = blockIdx.y;
    const int split = blockIdx.z;
    const int n_tiles = (n + BN - 1) / BN;
    const int m_tiles = (m + BM - 1) / BM;
    const int k_iters_total = k / BK;
    const int k_per_split = k / SPLIT_K;
    const int k_start = split * k_per_split;
    const int k_end = (split == SPLIT_K - 1) ? k : (split + 1) * k_per_split;
    const int k_iter_start = k_start / BK;
    const int k_iter_end = k_end / BK;

    __shared__ __align__(16) unsigned char smem_raw[SMEM_BYTES];
    __half (*As)[BM][BK + 8] = reinterpret_cast<__half (*)[BM][BK + 8]>(smem_raw);
    __half (*Bs)[BN][BK + 8] = reinterpret_cast<__half (*)[BN][BK + 8]>(smem_raw + AS_TOTAL_BYTES);
    float (*Cs)[BN] = reinterpret_cast<float (*)[BN]>(smem_raw);

    __shared__ uint64_t full_bar[STAGES];
    __shared__ uint64_t empty_bar[STAGES];

    if (threadIdx.x == 0) {
        #pragma unroll
        for (int s = 0; s < STAGES; ++s) {
            mbarrier_init(&full_bar[s], PRODUCER_THREADS);
            mbarrier_init(&empty_bar[s], CONSUMER_WARPS);
        }
    }
    __syncthreads();

    int warp_id = (threadIdx.x / 32) - 2;
    int num_frags = 0;
    int frag_ids[6];
    if (warp_id >= 0 && warp_id < 6) {
        switch (warp_id) {
            case 0: num_frags = 6; frag_ids[0]=0; frag_ids[1]=1; frag_ids[2]=2; frag_ids[3]=3; frag_ids[4]=4; frag_ids[5]=5; break;
            case 1: num_frags = 6; frag_ids[0]=6; frag_ids[1]=7; frag_ids[2]=8; frag_ids[3]=9; frag_ids[4]=10; frag_ids[5]=11; break;
            case 2: num_frags = 5; frag_ids[0]=12; frag_ids[1]=13; frag_ids[2]=14; frag_ids[3]=15; frag_ids[4]=16; break;
            case 3: num_frags = 5; frag_ids[0]=17; frag_ids[1]=18; frag_ids[2]=19; frag_ids[3]=20; frag_ids[4]=21; break;
            case 4: num_frags = 5; frag_ids[0]=22; frag_ids[1]=23; frag_ids[2]=24; frag_ids[3]=25; frag_ids[4]=26; break;
            case 5: num_frags = 5; frag_ids[0]=27; frag_ids[1]=28; frag_ids[2]=29; frag_ids[3]=30; frag_ids[4]=31; break;
        }
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[6];
    if (warp_id >= 0 && warp_id < 6) {
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            if (i < num_frags) wmma::fill_fragment(acc[i], 0.0f);
        }
    }

    if (threadIdx.x < PRODUCER_THREADS) {
        int t = threadIdx.x;
        int total_iters = k_iter_end - k_iter_start;
        for (int it = 0; it < total_iters; ++it) {
            int k_iter = k_iter_start + it;
            int stage = it % STAGES;
            if (it >= STAGES) {
                int phase = ((it / STAGES) - 1) & 1;
                mbarrier_wait(&empty_bar[stage], phase);
            }
            int k0 = k_iter * BK;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int v = t + j * PRODUCER_THREADS;
                int row = v >> 2;
                int vec = v & 3;
                int gm = m_tile * BM + row;
                cp_async_16(&As[stage][row][vec*8], x + (size_t)gm * k + k0 + vec*8);
            }
            cp_async_commit();

            int group = k_iter / K_ITERS_PER_GROUP;
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                int row = t + r * PRODUCER_THREADS;
                __half scale = packed_s[((size_t)group * n_tiles + n_tile) * BN + row];
                __half2 scale2 = __halves2half2(scale, scale);
                const int4* wptr = reinterpret_cast<const int4*>(
                    packed_w + (((size_t)n_tile * k_iters_total + k_iter) * BN + row) * W_WORDS_PER_ROW);
                int4 w = *wptr;
                unsigned int words[4] = {w.x, w.y, w.z, w.w};
                #pragma unroll
                for (int wi = 0; wi < W_WORDS_PER_ROW; ++wi) {
                    unsigned int packed = words[wi];
                    #pragma unroll
                    for (int j = 0; j < 8; j += 2) {
                        int nib0 = (packed >> (4 * j)) & 0xF;
                        int nib1 = (packed >> (4 * (j + 1))) & 0xF;
                        __half2 v = __floats2half2_rn((float)(nib0 - 8), (float)(nib1 - 8));
                        __half2 w2 = __hmul2(v, scale2);
                        *reinterpret_cast<__half2*>(&Bs[stage][row][wi * 8 + j]) = w2;
                    }
                }
            }
            cp_async_wait_all();
            mbarrier_arrive(&full_bar[stage]);
        }
    } else {
        if (warp_id >= 0 && warp_id < 6) {
            int total_iters = k_iter_end - k_iter_start;
            for (int it = 0; it < total_iters; ++it) {
                int stage = it % STAGES;
                int phase = (it / STAGES) & 1;
                mbarrier_wait(&full_bar[stage], phase);
                #pragma unroll
                for (int kk = 0; kk < BK; kk += WMMA_K) {
                    #pragma unroll
                    for (int f = 0; f < 6; ++f) {
                        if (f < num_frags) {
                            int id = frag_ids[f];
                            int m_idx = id >> 3;
                            int n_idx = id & 7;
                            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frag;
                            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frag;
                            wmma::load_matrix_sync(a_frag, &As[stage][m_idx * 16][kk], BK + 8);
                            wmma::load_matrix_sync(b_frag, &Bs[stage][n_idx * 16][kk], BK + 8);
                            wmma::mma_sync(acc[f], a_frag, b_frag, acc[f]);
                        }
                    }
                }
                __syncwarp();
                if (threadIdx.x % 32 == 0) {
                    mbarrier_arrive(&empty_bar[stage]);
                }
            }
        }
    }

    __syncthreads();

    if (warp_id >= 0 && warp_id < 6) {
        #pragma unroll
        for (int f = 0; f < 6; ++f) {
            if (f < num_frags) {
                int id = frag_ids[f];
                int m_idx = id >> 3;
                int n_idx = id & 7;
                wmma::store_matrix_sync(&Cs[m_idx * 16][n_idx * 16], acc[f], BN, wmma::mem_row_major);
            }
        }
    }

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
        __half2 h = __floats2half2_rn(sum.x, sum.y);
        *reinterpret_cast<__half2*>(&y[(size_t)gm * n + gn]) = h;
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
