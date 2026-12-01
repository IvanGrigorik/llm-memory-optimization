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
constexpr int WMMA_N = 8;
constexpr int WMMA_K = 16;
constexpr int THREADS = 128;
constexpr int WARPS = THREADS / 32;
constexpr int FRAGS = 4;
constexpr int STAGES = 4;
constexpr int SPLIT_K = 8;
constexpr int K_ITERS_PER_GROUP = W4_GROUP / BK;

constexpr int AS_STAGE_BYTES = BM * BK * (int)sizeof(__half);
constexpr int AS_TOTAL_BYTES = AS_STAGE_BYTES * STAGES;
constexpr int LUT_BYTES = 256 * (int)sizeof(__half2);
constexpr int CS_BYTES = BM * BN * (int)sizeof(float);
constexpr int SMEM_BYTES = (AS_TOTAL_BYTES + LUT_BYTES > CS_BYTES) ? (AS_TOTAL_BYTES + LUT_BYTES) : CS_BYTES;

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

__device__ __forceinline__ void cp_async_wait_group_1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_group_2() {
    asm volatile("cp.async.wait_group 2;\n" ::: "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                            const void* smem_ptr) {
    unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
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

__device__ __forceinline__ void init_lut(__half2* lut) {
    for (int idx = threadIdx.x; idx < 256; idx += THREADS) {
        int v0 = (idx & 0xF) - 8;
        int v1 = ((idx >> 4) & 0xF) - 8;
        lut[idx] = __floats2half2_rn((float)v0, (float)v1);
    }
}

__device__ __forceinline__ void load_A_stage(
    int stage, int k_iter, int m_tile, int k,
    const __half* __restrict__ x,
    __half (*As)[BM][BK],
    int t)
{
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int idx = t + i * THREADS;
        int a_row = idx >> 2;
        int a_vec = idx & 3;
        int gm = m_tile * BM + a_row;
        int k0 = k_iter * BK;
        int phys_vec = a_vec ^ ((a_row >> 1) & 3);
        cp_async_16(&As[stage][a_row][phys_vec * 8], x + (size_t)gm * k + k0 + a_vec * 8);
    }
    cp_async_commit();
}

__global__ void repack_w4a16_w_kernel(const unsigned int* __restrict__ qweight,
                                      unsigned int* __restrict__ packed_w,
                                      int n, int k, int n_tiles) {
    int total = n_tiles * WARPS * (k / BK) * FRAGS * 32;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int lane = idx % 32;
    int t = idx / 32;
    int frag = t % FRAGS;
    t /= FRAGS;
    int k_iter = t % (k / BK);
    t /= (k / BK);
    int warp_id = t % WARPS;
    t /= WARPS;
    int n_tile = t;

    int n_local = lane >> 2;
    int tid = lane & 3;
    int n_idx = n_tile * BN + warp_id * 32 + frag * 8 + n_local;
    if (n_idx >= n) {
        packed_w[idx] = 0;
        return;
    }
    int word_base = n_idx * (k / 8) + k_iter * 4;
    unsigned int w0 = qweight[word_base + 0];
    unsigned int w1 = qweight[word_base + 1];
    unsigned int w2 = qweight[word_base + 2];
    unsigned int w3 = qweight[word_base + 3];
    int shift0 = 4 * (tid * 2);
    int shift1 = 4 * (tid * 2 + 1);
    unsigned int nib0 = (w0 >> shift0) & 0xF;
    unsigned int nib1 = (w0 >> shift1) & 0xF;
    unsigned int nib2 = (w1 >> shift0) & 0xF;
    unsigned int nib3 = (w1 >> shift1) & 0xF;
    unsigned int nib4 = (w2 >> shift0) & 0xF;
    unsigned int nib5 = (w2 >> shift1) & 0xF;
    unsigned int nib6 = (w3 >> shift0) & 0xF;
    unsigned int nib7 = (w3 >> shift1) & 0xF;
    unsigned int packed = nib0 | (nib1 << 4) | (nib2 << 8) | (nib3 << 12) |
                          (nib4 << 16) | (nib5 << 20) | (nib6 << 24) | (nib7 << 28);
    packed_w[idx] = packed;
}

__global__ void repack_w4a16_s_kernel(const __half* __restrict__ scales,
                                      __half* __restrict__ packed_s,
                                      int n, int k, int n_tiles) {
    int groups = k / W4_GROUP;
    int total = n_tiles * WARPS * groups * FRAGS * 8;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int n_local = idx % 8;
    int t = idx / 8;
    int frag = t % FRAGS;
    t /= FRAGS;
    int group = t % groups;
    t /= groups;
    int warp_id = t % WARPS;
    t /= WARPS;
    int n_tile = t;

    int n_idx = n_tile * BN + warp_id * 32 + frag * 8 + n_local;
    __half val = __float2half(0.0f);
    if (n_idx < n) {
        val = scales[n_idx * groups + group];
    }
    packed_s[idx] = val;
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
    __half (*As)[BM][BK] = reinterpret_cast<__half (*)[BM][BK]>(smem_raw);
    __half2* lut = reinterpret_cast<__half2*>(smem_raw + AS_TOTAL_BYTES);
    float (*Cs)[BN] = reinterpret_cast<float (*)[BN]>(smem_raw);

    init_lut(lut);
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int groupID = lane >> 2;
    int tid = lane & 3;
    int n_local = lane >> 2;

    float acc[FRAGS][4][4];
    #pragma unroll
    for (int nf = 0; nf < FRAGS; ++nf) {
        #pragma unroll
        for (int f = 0; f < 4; ++f) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[nf][f][i] = 0.0f;
            }
        }
    }

    const int groups_total = k / W4_GROUP;
    const int pw_warp_stride = k_iters_total * FRAGS * 32;
    const int pw_base_warp = (n_tile * WARPS + warp_id) * pw_warp_stride;
    const int ps_warp_stride = groups_total * FRAGS * 8;
    const int ps_base_warp = (n_tile * WARPS + warp_id) * ps_warp_stride;

    if (total_iters > 0) load_A_stage(0, k_iter_start + 0, m_tile, k, x, As, threadIdx.x);
    if (total_iters > 1) load_A_stage(1, k_iter_start + 1, m_tile, k, x, As, threadIdx.x);
    if (total_iters > 2) load_A_stage(2, k_iter_start + 2, m_tile, k, x, As, threadIdx.x);

    for (int it = 0; it < total_iters; ++it) {
        int remaining = total_iters - it;
        if (remaining > 2) {
            cp_async_wait_group_2();
        } else if (remaining == 2) {
            cp_async_wait_group_1();
        } else {
            cp_async_wait_all();
        }
        __syncthreads();

        int cur_stage = it % STAGES;

        if (it + STAGES - 1 < total_iters) {
            load_A_stage((it + STAGES - 1) % STAGES,
                         k_iter_start + it + STAGES - 1,
                         m_tile, k, x, As, threadIdx.x);
        }

        int k_iter = k_iter_start + it;
        int base_w = pw_base_warp + k_iter * (FRAGS * 32);
        int group = k_iter / K_ITERS_PER_GROUP;

        uint32_t B[FRAGS][4];
        #pragma unroll
        for (int nf = 0; nf < FRAGS; ++nf) {
            uint32_t packed = packed_w[base_w + nf * 32 + lane];
            __half scale = packed_s[ps_base_warp + group * (FRAGS * 8) + nf * 8 + n_local];
            __half2 scale2 = __halves2half2(scale, scale);

            unsigned int byte0 = (packed >> 0) & 0xFF;
            unsigned int byte1 = (packed >> 8) & 0xFF;
            unsigned int byte2 = (packed >> 16) & 0xFF;
            unsigned int byte3 = (packed >> 24) & 0xFF;

            __half2 b0_kk0_h = __hmul2(lut[byte0], scale2);
            __half2 b1_kk0_h = __hmul2(lut[byte1], scale2);
            __half2 b0_kk16_h = __hmul2(lut[byte2], scale2);
            __half2 b1_kk16_h = __hmul2(lut[byte3], scale2);

            B[nf][0] = *reinterpret_cast<uint32_t*>(&b0_kk0_h);
            B[nf][1] = *reinterpret_cast<uint32_t*>(&b1_kk0_h);
            B[nf][2] = *reinterpret_cast<uint32_t*>(&b0_kk16_h);
            B[nf][3] = *reinterpret_cast<uint32_t*>(&b1_kk16_h);
        }

        #pragma unroll
        for (int f = 0; f < 4; ++f) {
            int row = lane % 16;
            int col = (lane / 16) * 8;
            int a_row = f * 16 + row;
            int logical_chunk = (0 + col) / 8;
            int phys_chunk = logical_chunk ^ ((a_row >> 1) & 3);
            const __half* a_ptr = &As[cur_stage][a_row][phys_chunk * 8];
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, a_ptr);
            #pragma unroll
            for (int nf = 0; nf < FRAGS; ++nf) {
                mma_m16n8k16(acc[nf][f][0], acc[nf][f][1], acc[nf][f][2], acc[nf][f][3],
                             a0, a1, a2, a3, B[nf][0], B[nf][1]);
            }
        }

        #pragma unroll
        for (int f = 0; f < 4; ++f) {
            int row = lane % 16;
            int col = (lane / 16) * 8;
            int a_row = f * 16 + row;
            int logical_chunk = (16 + col) / 8;
            int phys_chunk = logical_chunk ^ ((a_row >> 1) & 3);
            const __half* a_ptr = &As[cur_stage][a_row][phys_chunk * 8];
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, a_ptr);
            #pragma unroll
            for (int nf = 0; nf < FRAGS; ++nf) {
                mma_m16n8k16(acc[nf][f][0], acc[nf][f][1], acc[nf][f][2], acc[nf][f][3],
                             a0, a1, a2, a3, B[nf][2], B[nf][3]);
            }
        }
    }

    __syncthreads();

    #pragma unroll
    for (int nf = 0; nf < FRAGS; ++nf) {
        #pragma unroll
        for (int f = 0; f < 4; ++f) {
            int m0 = f * 16;
            int n0 = warp_id * 32 + nf * 8;
            int row0 = groupID;
            int row1 = groupID + 8;
            int col0 = 2 * tid;
            int col1 = col0 + 1;
            Cs[m0 + row0][n0 + col0] = acc[nf][f][0];
            Cs[m0 + row0][n0 + col1] = acc[nf][f][1];
            Cs[m0 + row1][n0 + col0] = acc[nf][f][2];
            Cs[m0 + row1][n0 + col1] = acc[nf][f][3];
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

inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales,
                                  unsigned int* packed_w, __half* packed_s,
                                  int n, int k, cudaStream_t stream) {
    int n_tiles = (n + BN - 1) / BN;
    int k_iters = k / BK;
    int groups = k / W4_GROUP;

    int total_w = n_tiles * WARPS * k_iters * FRAGS * 32;
    int block = 256;
    int grid_w = (total_w + block - 1) / block;
    repack_w4a16_w_kernel<<<grid_w, block, 0, stream>>>(qweight, packed_w, n, k, n_tiles);

    int total_s = n_tiles * WARPS * groups * FRAGS * 8;
    int grid_s = (total_s + block - 1) / block;
    repack_w4a16_s_kernel<<<grid_s, block, 0, stream>>>(scales, packed_s, n, k, n_tiles);

    int n_tiles_alloc = (n + BN - 1) / BN;
    int m_tiles_alloc = 1;
    size_t bytes = (size_t)SPLIT_K * m_tiles_alloc * n_tiles_alloc * BM * BN * sizeof(float);
    ensure_partial(bytes);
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
