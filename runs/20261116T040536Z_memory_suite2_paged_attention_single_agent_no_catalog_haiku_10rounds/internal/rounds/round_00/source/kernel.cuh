// Baseline paged-KV decode attention. Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

constexpr int PA_PAGE_SIZE = 16;   // tokens per KV page
constexpr int PA_HEAD_DIM = 128;   // one thread per head dimension

// One block per (query head, sequence), one thread per head dimension. Each token costs a block-wide dot product
// (two barriers) and an online-softmax update. Every query head re-reads its KV head, so with grouped-query
// attention each K/V byte is loaded num_q_heads / num_kv_heads times.
__global__ void paged_attention_kernel(const __half* __restrict__ q, const __half* __restrict__ k_cache,
                                       const __half* __restrict__ v_cache, const int* __restrict__ block_table,
                                       const int* __restrict__ seq_lens, float* __restrict__ out, int num_q_heads,
                                       int num_kv_heads, int max_pages_per_seq, float scale) {
    const int h = blockIdx.x, b = blockIdx.y, d = threadIdx.x, lane = d & 31, warp = d >> 5;
    const int kv_head = h / (num_q_heads / num_kv_heads);
    __shared__ float partial[PA_HEAD_DIM / 32];
    const float qd = __half2float(q[(static_cast<std::size_t>(b) * num_q_heads + h) * PA_HEAD_DIM + d]);
    const int len = seq_lens[b];
    float m = -INFINITY, l = 0.0f, acc = 0.0f;
    for (int t = 0; t < len; ++t) {
        const int page = block_table[static_cast<std::size_t>(b) * max_pages_per_seq + t / PA_PAGE_SIZE];
        const std::size_t base =
            ((static_cast<std::size_t>(page) * PA_PAGE_SIZE + t % PA_PAGE_SIZE) * num_kv_heads + kv_head) * PA_HEAD_DIM;
        float dot = qd * __half2float(k_cache[base + d]);
        for (int offset = 16; offset > 0; offset >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, offset);
        if (lane == 0) partial[warp] = dot;
        __syncthreads();
        float s = 0.0f;
        for (int w = 0; w < PA_HEAD_DIM / 32; ++w) s += partial[w];
        s *= scale;
        __syncthreads();
        const float m_new = fmaxf(m, s);
        const float correction = expf(m - m_new);
        const float p = expf(s - m_new);
        l = l * correction + p;
        acc = acc * correction + p * __half2float(v_cache[base + d]);
        m = m_new;
    }
    out[(static_cast<std::size_t>(b) * num_q_heads + h) * PA_HEAD_DIM + d] = acc / l;
}

inline void launch_paged_attention(const __half* q, const __half* k_cache, const __half* v_cache,
                                   const int* block_table, const int* seq_lens, float* out, int batch,
                                   int num_q_heads, int num_kv_heads, int max_pages_per_seq, float scale,
                                   cudaStream_t stream) {
    const dim3 grid(num_q_heads, batch);
    paged_attention_kernel<<<grid, PA_HEAD_DIM, 0, stream>>>(q, k_cache, v_cache, block_table, seq_lens, out,
                                                             num_q_heads, num_kv_heads, max_pages_per_seq, scale);
}
