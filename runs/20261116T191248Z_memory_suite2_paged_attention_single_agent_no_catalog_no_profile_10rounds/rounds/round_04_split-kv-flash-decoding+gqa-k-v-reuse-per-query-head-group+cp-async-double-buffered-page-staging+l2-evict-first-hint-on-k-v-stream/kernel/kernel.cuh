// Paged-KV decode attention: split-KV (flash-decoding) with cp.async page staging.
// Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

constexpr int PA_PAGE_SIZE = 16;                            // tokens per KV page
constexpr int PA_HEAD_DIM = 128;                            // head dim
constexpr int PA_PAGE_HALVES = PA_PAGE_SIZE * PA_HEAD_DIM;  // halves per K (or V) page
constexpr int PA_CHUNK = 1024;                              // tokens processed per split block
constexpr int PA_PART_STRIDE = PA_HEAD_DIM + 4;             // acc[128] | m | l | pad (16B aligned)

__device__ __forceinline__ float pa_exp2(float x) {
    float r;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Streaming 16B global->shared copy; the K/V stream is marked L2 evict_first so that it does not
// evict the (small, reused) split partials from L2.
__device__ __forceinline__ void pa_cp_async16(void* dst, const void* src, unsigned long long pol) {
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "l"(pol));
}
__device__ __forceinline__ void pa_cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void pa_cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

// One block per (kv head, split, sequence); kv head varies fastest so the blocks that read the same
// physical pages are co-scheduled (their 256B rows tile one contiguous page span).
// Each warp owns one query head of the GQA group, so each K/V byte is fetched once per group.
// Pages are staged in shared memory with a cp.async double buffer; partials go to scratch (kernel 2).
__global__ void __launch_bounds__(512) paged_attention_kernel(
        const __half* __restrict__ q, const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
        const int* __restrict__ block_table, const int* __restrict__ seq_lens, float* __restrict__ partial,
        int num_q_heads, int num_kv_heads, int max_pages_per_seq, float scale_log2e, int num_splits) {
    const int kv_head = blockIdx.x;
    const int split = blockIdx.y;
    const int b = blockIdx.z;
    const int group = num_q_heads / num_kv_heads;

    const int len = seq_lens[b];
    const int start = split * PA_CHUNK;
    if (start >= len) return;
    const int end = min(len, start + PA_CHUNK);

    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int nwarps = nthreads >> 5;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane4 = lane << 2;

    unsigned long long l2pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(l2pol));

    __shared__ __half sm_k[2][PA_PAGE_HALVES];
    __shared__ __half sm_v[2][PA_PAGE_HALVES];

    const int page_lo = start / PA_PAGE_SIZE;
    const int page_hi = (end + PA_PAGE_SIZE - 1) / PA_PAGE_SIZE;
    const size_t kv_stride = static_cast<size_t>(num_kv_heads) * PA_HEAD_DIM;
    const int nchunks = 2 * PA_PAGE_SIZE * (PA_HEAD_DIM / 8);  // 16B chunks per K+V page

    auto stage = [&](int page, int buf) {
        const int phys = block_table[static_cast<size_t>(b) * max_pages_per_seq + page];
        const __half* kb =
            k_cache + (static_cast<size_t>(phys) * PA_PAGE_SIZE * num_kv_heads + kv_head) * PA_HEAD_DIM;
        const __half* vb =
            v_cache + (static_cast<size_t>(phys) * PA_PAGE_SIZE * num_kv_heads + kv_head) * PA_HEAD_DIM;
        for (int c = tid; c < nchunks; c += nthreads) {
            const int row = c >> 4;
            const int part = (c & 15) << 3;  // half offset inside the 128-half row
            if (row < PA_PAGE_SIZE) {
                pa_cp_async16(&sm_k[buf][row * PA_HEAD_DIM + part], kb + static_cast<size_t>(row) * kv_stride + part,
                              l2pol);
            } else {
                const int r = row - PA_PAGE_SIZE;
                pa_cp_async16(&sm_v[buf][r * PA_HEAD_DIM + part], vb + static_cast<size_t>(r) * kv_stride + part,
                              l2pol);
            }
        }
    };

    const int kv_base = kv_head * group;
    for (int hh = warp; hh < group; hh += nwarps) {
        const int h = kv_base + hh;
        const __half* qp = q + static_cast<size_t>(b * num_q_heads + h) * PA_HEAD_DIM + lane4;
        const float2 q0 = __half22float2(*reinterpret_cast<const half2*>(qp));
        const float2 q1 = __half22float2(*reinterpret_cast<const half2*>(qp + 2));

        float m = -1e30f, l = 0.0f;
        float2 a0 = make_float2(0.0f, 0.0f), a1 = make_float2(0.0f, 0.0f);

        int buf = 0;
        stage(page_lo, 0);
        pa_cp_commit();
        for (int pg = page_lo; pg < page_hi; ++pg) {
            if (pg + 1 < page_hi) {
                stage(pg + 1, buf ^ 1);
                pa_cp_commit();
                pa_cp_wait<1>();
            } else {
                pa_cp_wait<0>();
            }
            __syncthreads();
            const int ntok = min(PA_PAGE_SIZE, end - pg * PA_PAGE_SIZE);
            const __half* ks = sm_k[buf] + lane4;
            const __half* vs = sm_v[buf] + lane4;
            for (int t = 0; t < ntok; ++t) {
                const float2 k0 = __half22float2(*reinterpret_cast<const half2*>(ks));
                const float2 k1 = __half22float2(*reinterpret_cast<const half2*>(ks + 2));
                ks += PA_HEAD_DIM;
                float dot = q0.x * k0.x + q0.y * k0.y + q1.x * k1.x + q1.y * k1.y;
                dot += __shfl_xor_sync(0xffffffffu, dot, 16);
                dot += __shfl_xor_sync(0xffffffffu, dot, 8);
                dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                const float s = dot * scale_log2e;
                const float2 v0 = __half22float2(*reinterpret_cast<const half2*>(vs));
                const float2 v1 = __half22float2(*reinterpret_cast<const half2*>(vs + 2));
                vs += PA_HEAD_DIM;
                if (s > m) {  // new running max (warp-uniform branch)
                    const float alpha = pa_exp2(m - s);
                    l = fmaf(l, alpha, 1.0f);
                    a0.x = fmaf(a0.x, alpha, v0.x);
                    a0.y = fmaf(a0.y, alpha, v0.y);
                    a1.x = fmaf(a1.x, alpha, v1.x);
                    a1.y = fmaf(a1.y, alpha, v1.y);
                    m = s;
                } else {
                    const float p = pa_exp2(s - m);
                    l += p;
                    a0.x = fmaf(p, v0.x, a0.x);
                    a0.y = fmaf(p, v0.y, a0.y);
                    a1.x = fmaf(p, v1.x, a1.x);
                    a1.y = fmaf(p, v1.y, a1.y);
                }
            }
            __syncthreads();
            buf ^= 1;
        }

        float* pb = partial +
                    (static_cast<size_t>(b * num_q_heads + h) * num_splits + split) * PA_PART_STRIDE;
        *reinterpret_cast<float4*>(pb + lane4) = make_float4(a0.x, a0.y, a1.x, a1.y);
        if (lane == 0) {
            pb[PA_HEAD_DIM] = m;
            pb[PA_HEAD_DIM + 1] = l;
        }
        __syncthreads();
    }
}

// Combine split partials: out = sum_s acc_s * exp2(m_s - M) / sum_s l_s * exp2(m_s - M).
__global__ void __launch_bounds__(128) pa_combine_kernel(const float* __restrict__ partial,
                                                         const int* __restrict__ seq_lens,
                                                         float* __restrict__ out, int num_q_heads,
                                                         int num_splits) {
    const int h = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    const int len = seq_lens[b];
    int ns = (len + PA_CHUNK - 1) / PA_CHUNK;
    if (ns > num_splits) ns = num_splits;
    const float* base =
        partial + static_cast<size_t>(b * num_q_heads + h) * num_splits * PA_PART_STRIDE;
    float M = -1e30f;
    for (int s = 0; s < ns; ++s) M = fmaxf(M, __ldcg(base + s * PA_PART_STRIDE + PA_HEAD_DIM));
    float sum = 0.0f, acc = 0.0f;
    for (int s = 0; s < ns; ++s) {
        const float* pb = base + s * PA_PART_STRIDE;
        const float w = pa_exp2(__ldcg(pb + PA_HEAD_DIM) - M);
        sum += __ldcg(pb + PA_HEAD_DIM + 1) * w;
        acc += __ldcg(pb + d) * w;
    }
    out[static_cast<size_t>(b * num_q_heads + h) * PA_HEAD_DIM + d] = acc / sum;
}

inline void launch_paged_attention(const __half* q, const __half* k_cache, const __half* v_cache,
                                   const int* block_table, const int* seq_lens, float* out, int batch,
                                   int num_q_heads, int num_kv_heads, int max_pages_per_seq, float scale,
                                   cudaStream_t stream) {
    const int group = num_q_heads / num_kv_heads;
    const int max_tokens = max_pages_per_seq * PA_PAGE_SIZE;
    const int num_splits = (max_tokens + PA_CHUNK - 1) / PA_CHUNK;

    const size_t need = static_cast<size_t>(batch) * num_q_heads * num_splits * PA_PART_STRIDE * sizeof(float);
    static float* scratch = nullptr;
    static size_t cap = 0;
    if (need > cap) {
        if (scratch != nullptr) cudaFree(scratch);
        scratch = nullptr;
        cudaMalloc(reinterpret_cast<void**>(&scratch), need);
        cap = (scratch != nullptr) ? need : 0;
    }

    const int threads = 32 * (group < 16 ? group : 16);
    const dim3 grid(num_kv_heads, num_splits, batch);
    paged_attention_kernel<<<grid, threads, 0, stream>>>(
        q, k_cache, v_cache, block_table, seq_lens, scratch, num_q_heads, num_kv_heads, max_pages_per_seq,
        scale * 1.4426950408889634f, num_splits);

    const dim3 grid2(num_q_heads, batch);
    pa_combine_kernel<<<grid2, PA_HEAD_DIM, 0, stream>>>(scratch, seq_lens, out, num_q_heads, num_splits);
}
