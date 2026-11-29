// Paged-KV decode attention: split-KV (flash-decoding) with cp.async page staging.
// Single kernel: the last block of each (sequence, kv head) reduces the split partials.
// Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

constexpr int PA_PAGE_SIZE = 16;
constexpr int PA_HEAD_DIM = 128;
constexpr int PA_PAGE_HALVES = PA_PAGE_SIZE * PA_HEAD_DIM;
constexpr int PA_CHUNK = 512;
constexpr int PA_PART_STRIDE = PA_HEAD_DIM + 4;

__device__ __forceinline__ float pa_exp2(float x) {
    float r;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void pa_cp_async16(void* dst, const void* src, unsigned long long pol) {
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" ::"r"(d), "l"(src), "l"(pol));
}
__device__ __forceinline__ void pa_cp_commit() { asm volatile("cp.async.commit_group;"); }
template <int N>
__device__ __forceinline__ void pa_cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N)); }

__device__ __forceinline__ void pa_stg128(float* p, float4 v, unsigned long long pol) {
    asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1,%2,%3,%4}, %5;" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z),
                 "f"(v.w), "l"(pol));
}
__device__ __forceinline__ void pa_stg64(float* p, float a, float c, unsigned long long pol) {
    asm volatile("st.global.L2::cache_hint.v2.f32 [%0], {%1,%2}, %3;" ::"l"(p), "f"(a), "f"(c), "l"(pol));
}

// One block per (kv head, split, sequence). Warps share one staged K/V page across the GQA group.
// The next page-table entry is prefetched while the current page's copy is in flight.
__global__ void __launch_bounds__(512) paged_attention_kernel(
        const __half* __restrict__ q, const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
        const int* __restrict__ block_table, const int* __restrict__ seq_lens, float* __restrict__ partial,
        int* __restrict__ counters, float* __restrict__ out, int num_q_heads, int num_kv_heads,
        int max_pages_per_seq, float scale_log2e, int num_splits) {
    const int kv_head = blockIdx.x;
    const int split = blockIdx.y;
    const int b = blockIdx.z;
    const int group = num_q_heads / num_kv_heads;

    const int len = seq_lens[b];
    const int start = split * PA_CHUNK;
    if (start >= len) return;
    const int end = min(len, start + PA_CHUNK);
    const int nactive = min(num_splits, (len + PA_CHUNK - 1) / PA_CHUNK);

    const int tid = threadIdx.x;
    const int nthreads = blockDim.x;
    const int nwarps = nthreads >> 5;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane4 = lane << 2;

    unsigned long long l2first, l2last;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(l2first));
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(l2last));

    __shared__ __half sm_k[PA_PAGE_HALVES];
    __shared__ __half sm_v[PA_PAGE_HALVES];
    __shared__ int s_last;

    const int page_lo = start / PA_PAGE_SIZE;
    const int page_hi = (end + PA_PAGE_SIZE - 1) / PA_PAGE_SIZE;
    const int* tbl = block_table + static_cast<size_t>(b) * max_pages_per_seq;
    const size_t kv_stride = static_cast<size_t>(num_kv_heads) * PA_HEAD_DIM;
    const int nchunks = 2 * PA_PAGE_SIZE * (PA_HEAD_DIM / 8);  // 16B chunks per K+V page

    auto stage = [&](int phys) {
        const __half* kb = k_cache + (static_cast<size_t>(phys) * PA_PAGE_SIZE * num_kv_heads + kv_head) * PA_HEAD_DIM;
        const __half* vb = v_cache + (static_cast<size_t>(phys) * PA_PAGE_SIZE * num_kv_heads + kv_head) * PA_HEAD_DIM;
        for (int c = tid; c < nchunks; c += nthreads) {
            const int row = c >> 4;
            const int part = (c & 15) << 3;  // half offset inside the 128-half row
            if (row < PA_PAGE_SIZE) {
                pa_cp_async16(&sm_k[row * PA_HEAD_DIM + part], kb + static_cast<size_t>(row) * kv_stride + part, l2first);
            } else {
                const int r = row - PA_PAGE_SIZE;
                pa_cp_async16(&sm_v[r * PA_HEAD_DIM + part], vb + static_cast<size_t>(r) * kv_stride + part, l2first);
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

        int phys = __ldg(tbl + page_lo);
        for (int pg = page_lo; pg < page_hi; ++pg) {
            const int cur = phys;
            if (pg + 1 < page_hi) phys = __ldg(tbl + pg + 1);  // prefetch, hidden by the copy wait
            stage(cur);
            pa_cp_commit();
            pa_cp_wait<0>();
            __syncthreads();
            const int ntok = min(PA_PAGE_SIZE, end - pg * PA_PAGE_SIZE);
            const __half* ks = sm_k + lane4;
            const __half* vs = sm_v + lane4;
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
        }

        float* pb = partial + (static_cast<size_t>(b * num_q_heads + h) * num_splits + split) * PA_PART_STRIDE;
        pa_stg128(pb + lane4, make_float4(a0.x, a0.y, a1.x, a1.y), l2last);
        if (lane == 0) pa_stg64(pb + PA_HEAD_DIM, m, l, l2last);
        if (group > nwarps) __syncthreads();  // only needed when a warp runs several heads
    }

    // ---- fused split reduction: the last arriving block of this (sequence, kv head) combines ----
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        int* cnt = counters + b * num_kv_heads + kv_head;
        const int old = atomicAdd(cnt, 1);
        s_last = (old == nactive - 1) ? 1 : 0;
        if (s_last) *cnt = 0;  // leave the counter ready for the next launch
    }
    __syncthreads();
    if (s_last) {
        __threadfence();
        for (int hh = 0; hh < group; ++hh) {
            const int h = kv_base + hh;
            const float* base = partial + (static_cast<size_t>(b * num_q_heads + h) * num_splits) * PA_PART_STRIDE;
            float M = -1e30f;
            for (int s = 0; s < nactive; ++s) M = fmaxf(M, __ldcg(base + s * PA_PART_STRIDE + PA_HEAD_DIM));
            float sum = 0.0f;
            for (int s = 0; s < nactive; ++s) {
                const float* pb = base + s * PA_PART_STRIDE;
                sum += __ldcg(pb + PA_HEAD_DIM + 1) * pa_exp2(__ldcg(pb + PA_HEAD_DIM) - M);
            }
            for (int d = tid; d < PA_HEAD_DIM; d += nthreads) {
                float acc = 0.0f;
                for (int s = 0; s < nactive; ++s) {
                    const float* pb = base + s * PA_PART_STRIDE;
                    acc += __ldcg(pb + d) * pa_exp2(__ldcg(pb + PA_HEAD_DIM) - M);
                }
                out[static_cast<size_t>(b * num_q_heads + h) * PA_HEAD_DIM + d] = acc / sum;
            }
        }
    }
}

inline void launch_paged_attention(const __half* q, const __half* k_cache, const __half* v_cache,
                                   const int* block_table, const int* seq_lens, float* out, int batch,
                                   int num_q_heads, int num_kv_heads, int max_pages_per_seq, float scale,
                                   cudaStream_t stream) {
    const int group = num_q_heads / num_kv_heads;
    const int max_tokens = max_pages_per_seq * PA_PAGE_SIZE;
    const int num_splits = (max_tokens + PA_CHUNK - 1) / PA_CHUNK;

    const size_t part_floats = static_cast<size_t>(batch) * num_q_heads * num_splits * PA_PART_STRIDE;
    const size_t cnt_ints = static_cast<size_t>(batch) * num_kv_heads;
    const size_t need = (part_floats + cnt_ints) * sizeof(float);

    static float* scratch = nullptr;
    static size_t cap = 0;
    if (need > cap) {
        if (scratch != nullptr) cudaFree(scratch);
        scratch = nullptr;
        cudaMalloc(reinterpret_cast<void**>(&scratch), need);
        cap = (scratch != nullptr) ? need : 0;
        if (scratch != nullptr)
            cudaMemsetAsync(scratch + part_floats, 0, cnt_ints * sizeof(float), stream);  // counters start at 0
    }
    int* counters = reinterpret_cast<int*>(scratch + part_floats);

    const int threads = 32 * (group < 16 ? group : 16);
    const dim3 grid(num_kv_heads, num_splits, batch);
    paged_attention_kernel<<<grid, threads, 0, stream>>>(q, k_cache, v_cache, block_table, seq_lens, scratch,
                                                          counters, out, num_q_heads, num_kv_heads,
                                                          max_pages_per_seq, scale * 1.4426950408889634f,
                                                          num_splits);
}
