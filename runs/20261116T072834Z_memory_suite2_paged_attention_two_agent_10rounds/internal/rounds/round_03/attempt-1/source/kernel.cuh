// Paged-KV decode attention.
// Round 3 (built on round 2):
//  * Cross-block exchange: the split partials are combined inside this kernel.
//    The last split block of each (seq, kv_head) group is elected with a global
//    atomic counter after a __threadfence, and it merges the log-sum-exp and
//    writes the FP32 output. The separate merge kernel launch is gone, so a
//    group's merge overlaps the remaining page work instead of waiting for the
//    whole grid to drain.
//  * Splits are finer (~16 work items per SM slot) so the very ragged context
//    lengths balance better and the drain wave is short.
//  * Partials move as float4 (one 16-B coalesced store/load per lane).
// Kept from round 2: 4-stage cp.async page pipeline with wait_group(2), one
// barrier per page, GQA shared-page reuse, FP32 online softmax in exp2 form.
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
constexpr int PA_WS_FLOATS = 8 << 20;                      // 32 MB split-partial workspace
constexpr int PA_MAX_GROUPS = 1 << 16;                     // (seq, kv_head) atomic counters
constexpr int PA_BLOCKS_PER_SM = 3;                        // 32 KB of staged pages -> 3 blocks/SM
constexpr int PA_ITEMS_PER_SLOT = 16;                      // split granularity for load balance

__device__ __align__(16) float g_pa_ws[PA_WS_FLOATS];
__device__ int g_pa_count[PA_MAX_GROUPS];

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

// Online softmax over a page range, one partial per (seq, kv_head, split).
// One warp per query head -> the GQA group reads each K/V page from shared once.
__global__ void paged_attention_kernel(const __half* __restrict__ q, const __half* __restrict__ k_cache,
                                       const __half* __restrict__ v_cache, const int* __restrict__ block_table,
                                       const int* __restrict__ seq_lens, float* __restrict__ out, int num_q_heads,
                                       int num_kv_heads, int max_pages_per_seq, float scale, int num_splits,
                                       int hgroups, int fuse) {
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
    __shared__ int s_last;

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
    const int grp = b * num_kv_heads + kv;
    float* rec = g_pa_ws + ((std::size_t)grp * num_splits + sp) * stride;
    if (active) {
        reinterpret_cast<float4*>(rec)[gh * (PA_HEAD_DIM / 4) + lane] = make_float4(acc0, acc1, acc2, acc3);
        rec[gqa * PA_HEAD_DIM + gh] = m;
        rec[gqa * PA_HEAD_DIM + gqa + gh] = l;
    }
    if (!fuse) return;

    // Cross-block exchange: the last split block of this (seq, kv_head) group
    // combines the partials, so there is no second kernel and no grid-wide wait.
    __threadfence();
    if (tid == 0) {
        const int total = num_splits * hgroups;
        const int done = atomicAdd(&g_pa_count[grp], 1);
        s_last = (done == total - 1) ? 1 : 0;
        if (s_last) g_pa_count[grp] = 0;   // leave it clean for the next launch
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    const float* base = g_pa_ws + (std::size_t)grp * num_splits * stride;
    for (int h2 = warp; h2 < gqa; h2 += warps) {
        const float* ml = base + gqa * PA_HEAD_DIM + h2;
        float mx = -INFINITY;
        for (int s = 0; s < num_splits; ++s) mx = fmaxf(mx, ml[(std::size_t)s * stride]);
        float4 tot = make_float4(0.f, 0.f, 0.f, 0.f);
        float lsum = 0.f;
        for (int s = 0; s < num_splits; ++s) {
            const float* r = base + (std::size_t)s * stride;
            const float w = exp2f(r[gqa * PA_HEAD_DIM + h2] - mx);
            const float4 a = reinterpret_cast<const float4*>(r)[h2 * (PA_HEAD_DIM / 4) + lane];
            tot.x += w * a.x;
            tot.y += w * a.y;
            tot.z += w * a.z;
            tot.w += w * a.w;
            lsum += w * r[gqa * PA_HEAD_DIM + gqa + h2];
        }
        const float inv = (lsum > 0.f) ? (1.f / lsum) : 0.f;
        reinterpret_cast<float4*>(out)[((std::size_t)b * num_q_heads + kv * gqa + h2) * (PA_HEAD_DIM / 4) + lane] =
            make_float4(tot.x * inv, tot.y * inv, tot.z * inv, tot.w * inv);
    }
}

// Fallback merge (only used if the grid has more groups than counters).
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

// SM count, queried once; it only affects how fine the splits are.
inline int pa_sm_count() {
    static int cached = -1;
    if (cached < 0) {
        int dev = 0, n = 0;
        cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) n = 142;
        cached = n;
    }
    return cached;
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
    const int slots = pa_sm_count() * PA_BLOCKS_PER_SM;
    int splits = 1;
    while (splits < 64 && base_blocks * splits < slots * PA_ITEMS_PER_SLOT) splits *= 2;
    const int max_splits = PA_WS_FLOATS / (base_blocks * stride);
    if (max_splits > 0 && splits > max_splits) splits = max_splits;
    if (splits < 1) splits = 1;

    const int groups = batch * num_kv_heads;
    const int fuse = (groups <= PA_MAX_GROUPS) ? 1 : 0;
    const dim3 grid(num_kv_heads * splits, batch, hgroups);
    paged_attention_kernel<<<grid, warps * 32, 0, stream>>>(q, k_cache, v_cache, block_table, seq_lens, out,
                                                            num_q_heads, num_kv_heads, max_pages_per_seq, scale,
                                                            splits, hgroups, fuse);
    if (!fuse) {
        const dim3 mgrid(num_q_heads, batch);
        paged_attention_merge_kernel<<<mgrid, PA_HEAD_DIM, 0, stream>>>(out, out, num_q_heads, num_kv_heads, splits);
    }
}
