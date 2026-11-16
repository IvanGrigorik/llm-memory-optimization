// Paged-KV decode attention.
// Round 2 (built on round 1): the page pipeline is 4 stages deep (3 pages
// prefetched, cp.async.wait_group 2) and the loop needs one block barrier per
// page instead of two: wait -> barrier -> issue page i+3 -> compute page i, so
// loads for pages i+1..i+3 stay in flight while the warps consume page i.
// Kept from round 1: GQA reuse (one warp per query head over one shared page
// tile), 16-B cp.async page copies, FP32 online softmax in exp2 form, split-KV
// flash decoding plus a small log-sum-exp merge kernel.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

constexpr int PA_PAGE_SIZE = 16;   // tokens per KV page
constexpr int PA_HEAD_DIM = 128;   // head dimension
constexpr int PA_STAGES = 4;       // 4-deep page pipeline (3 pages in flight)
constexpr int PA_CHUNKS = PA_HEAD_DIM / 8;                 // 16-B chunks per token row
constexpr int PA_PAGE_CHUNKS = PA_PAGE_SIZE * PA_CHUNKS;   // 256 chunks per page, per tensor
constexpr int PA_MAX_WARPS = 32;                           // one warp per query head
constexpr int PA_MIN_WARPS = 4;                            // enough threads to feed the loader
constexpr int PA_WS_FLOATS = 4 << 20;                      // 16 MB partial-score workspace

__device__ __align__(16) float g_pa_ws[PA_WS_FLOATS];

__device__ __forceinline__ void pa_cp_async16(void* dst, const void* src) {
    unsigned s = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(src));
}
__device__ __forceinline__ void pa_cp_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void pa_cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

// 2^x through the MUFU unit (ex2.approx); -inf maps to 0, which is what the
// masked-token probabilities need.
__device__ __forceinline__ float pa_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Stage one 16-token page of K and V for this kv head into shared memory with
// 16-B async copies (fully coalesced 256-B rows).
__device__ __forceinline__ void pa_load_page(__half* sK, __half* sV, const __half* __restrict__ k_cache,
                                             const __half* __restrict__ v_cache, const int* __restrict__ bt,
                                             int page_idx, int num_kv_heads, int kv, int tid, int nthreads) {
    const int page = bt[page_idx];
    const std::size_t base = ((std::size_t)page * PA_PAGE_SIZE * num_kv_heads + kv) * PA_HEAD_DIM;
    const std::size_t kv_stride = (std::size_t)num_kv_heads * PA_HEAD_DIM;
    for (int i = tid; i < PA_PAGE_CHUNKS; i += nthreads) {
        const int s = i >> 4, c = (i & 15) << 3;
        pa_cp_async16(sK + s * PA_HEAD_DIM + c, k_cache + base + (std::size_t)s * kv_stride + c);
        pa_cp_async16(sV + s * PA_HEAD_DIM + c, v_cache + base + (std::size_t)s * kv_stride + c);
    }
}

// Phase 1: online softmax over a page range, one partial per (seq, kv_head, split).
// One warp per query head -> the GQA group reads each K/V page from shared memory once.
__global__ void paged_attention_kernel(const __half* __restrict__ q, const __half* __restrict__ k_cache,
                                       const __half* __restrict__ v_cache, const int* __restrict__ block_table,
                                       const int* __restrict__ seq_lens, float* __restrict__ out, int num_q_heads,
                                       int num_kv_heads, int max_pages_per_seq, float scale, int num_splits) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gqa = num_q_heads / num_kv_heads;
    const int warps = blockDim.x >> 5;
    const int gh = blockIdx.z * warps + warp;       // query head inside the kv group
    const int b = blockIdx.y;
    const int kv = blockIdx.x % num_kv_heads;
    const int sp = blockIdx.x / num_kv_heads;

    __shared__ __half sK[PA_STAGES][PA_PAGE_SIZE * PA_HEAD_DIM];
    __shared__ __half sV[PA_STAGES][PA_PAGE_SIZE * PA_HEAD_DIM];

    const int nthreads = blockDim.x;
    const int len = seq_lens[b];
    const int npages = (len + PA_PAGE_SIZE - 1) / PA_PAGE_SIZE;
    const int per_split = (npages + num_splits - 1) / num_splits;
    int p0 = sp * per_split;
    int p1 = p0 + per_split;
    if (p0 > npages) p0 = npages;
    if (p1 > npages) p1 = npages;
    const int nloc = p1 - p0;
    const int* bt = block_table + (std::size_t)b * max_pages_per_seq;

    // 4 head-dim values of this lane, held in registers for the whole block
    float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f;
    const bool active = gh < gqa;
    if (active) {
        const __half* qp = q + ((std::size_t)b * num_q_heads + kv * gqa + gh) * PA_HEAD_DIM + lane * 4;
        const uint2 v = *reinterpret_cast<const uint2*>(qp);
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        q0 = a.x; q1 = a.y; q2 = c.x; q3 = c.y;
    }

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    float m = -INFINITY, l = 0.f;
    const float scale2 = scale * 1.4426950408889634f;

    // Prologue: prefetch PA_STAGES-1 pages, one cp.async group each (empty groups
    // are committed too, so the group index always tracks the page index).
    const int npre = (nloc < PA_STAGES - 1) ? nloc : (PA_STAGES - 1);
    for (int i = 0; i < PA_STAGES - 1; ++i) {
        if (i < npre) pa_load_page(sK[i], sV[i], k_cache, v_cache, bt, p0 + i, num_kv_heads, kv, tid, nthreads);
        pa_cp_commit();
    }

    int stage = 0;                        // stage holding page i
    int lstage = PA_STAGES - 1;           // stage being filled with page i+PA_STAGES-1
    for (int i = 0; i < nloc; ++i) {
        // Page i's group is complete once at most PA_STAGES-2 groups are pending.
        pa_cp_wait<PA_STAGES - 2>();
        // All warps are past the compute of page i-1, so stage (i-1)%S is free and
        // every warp can see the data of page i once it leaves this barrier.
        __syncthreads();

        const int nx = i + PA_STAGES - 1;
        if (nx < nloc) pa_load_page(sK[lstage], sV[lstage], k_cache, v_cache, bt, p0 + nx, num_kv_heads, kv, tid,
                                    nthreads);
        pa_cp_commit();

        if (active) {
            const __half* Kp = sK[stage];
            const __half* Vp = sV[stage];
            const int tvalid = min(PA_PAGE_SIZE, len - (p0 + i) * PA_PAGE_SIZE);
            float s2[PA_PAGE_SIZE];
#pragma unroll
            for (int t = 0; t < PA_PAGE_SIZE; ++t) {
                float dot = 0.f;
                if (t < tvalid) {
                    const uint2 kk = *reinterpret_cast<const uint2*>(Kp + t * PA_HEAD_DIM + lane * 4);
                    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&kk.x));
                    const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&kk.y));
                    dot = q0 * a.x + q1 * a.y + q2 * c.x + q3 * c.y;
                }
                dot += __shfl_xor_sync(0xffffffffu, dot, 16);
                dot += __shfl_xor_sync(0xffffffffu, dot, 8);
                dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                s2[t] = (t < tvalid) ? dot * scale2 : -INFINITY;
            }
            float mx = -INFINITY;
#pragma unroll
            for (int t = 0; t < PA_PAGE_SIZE; ++t) mx = fmaxf(mx, s2[t]);
            const float m_new = fmaxf(m, mx);
            const float corr = pa_exp2(m - m_new);
            acc0 *= corr; acc1 *= corr; acc2 *= corr; acc3 *= corr;
            float lsum = 0.f;
#pragma unroll
            for (int t = 0; t < PA_PAGE_SIZE; ++t) {
                const float p = pa_exp2(s2[t] - m_new);
                lsum += p;
                if (t < tvalid) {
                    const uint2 vv = *reinterpret_cast<const uint2*>(Vp + t * PA_HEAD_DIM + lane * 4);
                    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
                    const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
                    acc0 += p * a.x; acc1 += p * a.y; acc2 += p * c.x; acc3 += p * c.y;
                }
            }
            l = l * corr + lsum;
            m = m_new;
        }
        stage = (stage + 1) & (PA_STAGES - 1);
        lstage = (lstage + 1) & (PA_STAGES - 1);
    }

    // Publish this split's partial: acc for the group, then m and l per query head.
    const int stride = ((gqa * PA_HEAD_DIM + 2 * gqa) + 3) & ~3;
    float* rec = g_pa_ws + ((std::size_t)(b * num_kv_heads + kv) * num_splits + sp) * stride;
    if (active) {
        rec[gh * PA_HEAD_DIM + lane * 4 + 0] = acc0;
        rec[gh * PA_HEAD_DIM + lane * 4 + 1] = acc1;
        rec[gh * PA_HEAD_DIM + lane * 4 + 2] = acc2;
        rec[gh * PA_HEAD_DIM + lane * 4 + 3] = acc3;
        rec[gqa * PA_HEAD_DIM + gh] = m;
        rec[gqa * PA_HEAD_DIM + gqa + gh] = l;
    }
}

// Phase 2: merge the splits (log-sum-exp) and write the FP32 output.
__global__ void paged_attention_merge_kernel(const float* __restrict__ out_ignored, float* __restrict__ out,
                                             int num_q_heads, int num_kv_heads, int num_splits) {
    const int d = threadIdx.x;
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int gqa = num_q_heads / num_kv_heads;
    const int kv = h / gqa;
    const int gh = h - kv * gqa;
    const int stride = ((gqa * PA_HEAD_DIM + 2 * gqa) + 3) & ~3;
    const float* base = g_pa_ws + (std::size_t)(b * num_kv_heads + kv) * num_splits * stride;

    float mx = -INFINITY;
    for (int s = 0; s < num_splits; ++s) mx = fmaxf(mx, base[(std::size_t)s * stride + gqa * PA_HEAD_DIM + gh]);
    float total = 0.f, lsum = 0.f;
    for (int s = 0; s < num_splits; ++s) {
        const float* rec = base + (std::size_t)s * stride;
        const float w = exp2f(rec[gqa * PA_HEAD_DIM + gh] - mx);
        total += w * rec[gh * PA_HEAD_DIM + d];
        lsum += w * rec[gqa * PA_HEAD_DIM + gqa + gh];
    }
    out[((std::size_t)b * num_q_heads + h) * PA_HEAD_DIM + d] = (lsum > 0.f) ? (total / lsum) : 0.f;
}

inline void launch_paged_attention(const __half* q, const __half* k_cache, const __half* v_cache,
                                   const int* block_table, const int* seq_lens, float* out, int batch,
                                   int num_q_heads, int num_kv_heads, int max_pages_per_seq, float scale,
                                   cudaStream_t stream) {
    const int gqa = num_q_heads / num_kv_heads;
    int warps = (gqa < PA_MAX_WARPS) ? gqa : PA_MAX_WARPS;
    if (warps < PA_MIN_WARPS) warps = PA_MIN_WARPS;   // keep enough threads to feed the loader
    const int hgroups = (gqa + warps - 1) / warps;

    const int base_blocks = batch * num_kv_heads;
    const int stride = ((gqa * PA_HEAD_DIM + 2 * gqa) + 3) & ~3;
    int splits = 1;
    while (splits < 64 && base_blocks * splits < 24 * 142) splits *= 2;
    const int max_splits = PA_WS_FLOATS / (base_blocks * stride);
    if (splits > max_splits) splits = (max_splits > 0) ? max_splits : 1;

    const dim3 grid(num_kv_heads * splits, batch, hgroups);
    paged_attention_kernel<<<grid, warps * 32, 0, stream>>>(q, k_cache, v_cache, block_table, seq_lens, out,
                                                            num_q_heads, num_kv_heads, max_pages_per_seq, scale,
                                                            splits);
    const dim3 mgrid(num_q_heads, batch);
    paged_attention_merge_kernel<<<mgrid, PA_HEAD_DIM, 0, stream>>>(out, out, num_q_heads, num_kv_heads, splits);
}
