#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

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
constexpr int STAGES = 2;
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

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            const void* smem_ptr) {
    unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1,
                                                  const void* smem_ptr) {
    unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16(float& d0, float& d1, float& d2, float& d3,
                                             uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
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

__device__ __forceinline__ void load_w4a16_stage(
    int stage, int k_iter, int n_tile, int n_tiles, int k_iters_total,
    int m_tile, int k,
    const __half* __restrict__ x,
    const unsigned int* __restrict__ packed_w,
    const __half* __restrict__ packed_s,
    __half (*As)[BM][BK + 8],
    __half (*Bs)[BN][BK + 8],
    int t)
{
    int k0 = k_iter * BK;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int v = t + j * PRODUCER_THREADS;
        int row = v >> 2;
        int vec = v & 3;
        int gm = m_tile * BM + row;
        cp_async_16(&As[stage][row][vec * 8], x + (size_t)gm * k + k0 + vec * 8);
    }
    cp_async_commit();

    int group = k_iter / K_ITERS_PER_GROUP;
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        int row = t + r * PRODUCER_THREADS;
        __half scale = packed_s[((size_t)group * n_tiles + n_tile) * BN + row];
        __half2 scale2 = __halves2half2(scale, scale);
        const uint4* wptr = reinterpret_cast<const uint4*>(
            packed_w + (((size_t)n_tile * k_iters_total + k_iter) * BN + row) * W_WORDS_PER_ROW);
        uint4 w = *wptr;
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
}

__global__ __launch_bounds__(THREADS, 3)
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
    const int total_iters = k_iter_end - k_iter_start;

    __shared__ __align__(16) unsigned char smem_raw[SMEM_BYTES];
    __half (*As)[BM][BK + 8] = reinterpret_cast<__half (*)[BM][BK + 8]>(smem_raw);
    __half (*Bs)[BN][BK + 8] = reinterpret_cast<__half (*)[BN][BK + 8]>(smem_raw + AS_TOTAL_BYTES);
    float (*Cs)[BN] = reinterpret_cast<float (*)[BN]>(smem_raw);

    int warp_id = (threadIdx.x / 32) - 2;
    int lane = threadIdx.x & 31;
    int groupID = lane >> 2;
    int tid = lane & 3;

    int start = 0, count = 0;
    if (warp_id == 0) { start = 0; count = 6; }
    else if (warp_id == 1) { start = 6; count = 6; }
    else if (warp_id >= 2 && warp_id <= 5) { start = 12 + (warp_id - 2) * 5; count = 5; }

    float acc[6][2][4];
    if (warp_id >= 0 && warp_id < 6) {
        #pragma unroll
        for (int f = 0; f < 6; ++f) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[f][h][i] = 0.0f;
                }
            }
        }
    }

    if (threadIdx.x < PRODUCER_THREADS) {
        load_w4a16_stage(0, k_iter_start, n_tile, n_tiles, k_iters_total,
                         m_tile, k, x, packed_w, packed_s, As, Bs, threadIdx.x);
    }
    __syncthreads();

    for (int it = 0; it < total_iters; ++it) {
        int cur_stage = it % STAGES;
        if (threadIdx.x < PRODUCER_THREADS) {
            if (it + 1 < total_iters) {
                int next_stage = (it + 1) % STAGES;
                load_w4a16_stage(next_stage, k_iter_start + it + 1, n_tile, n_tiles, k_iters_total,
                                 m_tile, k, x, packed_w, packed_s, As, Bs, threadIdx.x);
            }
        } else {
            if (warp_id >= 0 && warp_id < 6) {
                #pragma unroll
                for (int kk = 0; kk < BK; kk += WMMA_K) {
                    int last_m = -1;
                    uint32_t a0, a1, a2, a3;
                    #pragma unroll
                    for (int f = 0; f < 6; ++f) {
                        if (f < count) {
                            int id = start + f;
                            int m_idx = id >> 3;
                            int n_idx = id & 7;
                            if (m_idx != last_m) {
                                int row = lane % 16;
                                int col = (lane / 16) * 8;
                                const __half* a_ptr = &As[cur_stage][m_idx * 16 + row][kk + col];
                                ldmatrix_x4(a0, a1, a2, a3, a_ptr);
                                last_m = m_idx;
                            }
                            #pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                int n_offset = n_idx * 16 + h * 8;
                                int row_b = lane & 7;
                                int col_b = ((lane >> 3) & 1) * 8;
                                const __half* b_ptr = &Bs[cur_stage][n_offset + row_b][kk + col_b];
                                uint32_t b0, b1;
                                ldmatrix_x2_trans(b0, b1, b_ptr);
                                mma_m16n8k16(acc[f][h][0], acc[f][h][1], acc[f][h][2], acc[f][h][3],
                                             a0, a1, a2, a3, b0, b1);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (warp_id >= 0 && warp_id < 6) {
        #pragma unroll
        for (int f = 0; f < 6; ++f) {
            if (f < count) {
                int id = start + f;
                int m_idx = id >> 3;
                int n_idx = id & 7;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    int m0 = m_idx * 16;
                    int n0 = n_idx * 16 + h * 8;
                    int row0 = groupID;
                    int row1 = groupID + 8;
                    int col0 = 2 * tid;
                    int col1 = col0 + 1;
                    Cs[m0 + row0][n0 + col0] = acc[f][h][0];
                    Cs[m0 + row0][n0 + col1] = acc[f][h][1];
                    Cs[m0 + row1][n0 + col0] = acc[f][h][2];
                    Cs[m0 + row1][n0 + col1] = acc[f][h][3];
                }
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
