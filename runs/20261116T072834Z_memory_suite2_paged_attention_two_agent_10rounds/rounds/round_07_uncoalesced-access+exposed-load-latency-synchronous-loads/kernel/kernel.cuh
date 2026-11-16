// Paged-KV decode attention.
// Round 7 (built on round 6):
//  * Uncoalesced access: a block now stages TWO adjacent KV heads, so one warp's
//    32 x 16-B cp.async copies cover a single contiguous 512-B run (adjacent
//    heads of a token sit next to each other in the paged cache) instead of two
//    256-B runs 2 KB apart. The per-split (m, l) scalars are stored by lane 0
//    only, and the block-table ids still issue one tile ahead.
//  * Exposed load latency: 8 warps per block (2 KV heads x gqa) with the same
//    3 x 8-token stage budget (24 KB dynamic shared) -> 4 blocks / 32 warps and
//    64 KB of staged tiles per SM (round 6: 7 blocks / 28 warps / 56 KB).
// Kept: cp.async staging with GQA reuse, per-sequence split count,
// atom.add.release publish with the in-kernel elected merge, float4 partials.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

constexpr int PA_PAGE_SIZE = 16;    // tokens per KV page
constexpr int PA_HEAD_DIM = 128;    // head dimension
constexpr int PA_TILE_TOKENS = 8;   // tokens staged per pipeline stage (half a page)
constexpr int PA_STAGES = 3;        // 3-stage tile pipeline (2 tiles in flight)
constexpr int PA_CHUNKS = PA_HEAD_DIM / 8;   // 16-B chunks per token row
constexpr int PA_MAX_WARPS = 32;             // cap on warps per block
constexpr int PA_MIN_WARPS = 4;              // enough threads to feed the loader
constexpr int PA_WS_FLOATS = 10 << 20;       // 40 MB split-partial workspace
constexpr int PA_MAX_GROUPS = 1 << 16;       // (seq, kv_head) atomic counters
constexpr int PA_TARGET_PAGES = 32;          // pages per split item
constexpr int PA_MAX_SPLITS = 32;            // cap on splits per group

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

// Release-ordered counter bump: orders this block's partial store before the
// atomic without a separate full __threadfence().
__device__ __forceinline__ int pa_atom_add_release(int* p, int v) {
    int r;
    asm volatile("atom.add.release.gpu.global.s32 %0, [%1], %2;" : "=r"(r) : "l"(p), "r"(v) : "memory");
    return r;
}

// 2^x through the MUFU unit (ex2.approx); -inf maps to 0, which is what the
// masked-token probabilities need.
__device__ __forceinline__ float pa_exp2(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Stage PA_TILE_TOKENS token rows of K and V for the kvpb heads starting at kv0
// with 16-B async copies. Shared layout is [token][kv][dim], so a warp's copies
// cover one contiguous 512-B (kvpb=2) run of the paged cache.
__device__ __forceinline__ void pa_load_tile(__half* sK, __half* sV, const __half* __restrict__ k_cache,
                                             const __half* __restrict__ v_cache, int page, int slot,
                                             int num_kv_heads, int kv0, int kshift, int tid, int nthreads) {
    const std::size_t base = (((std::size_t)page * PA_PAGE_SIZE + slot) * num_kv_heads + kv0) * PA_HEAD_DIM;
    const std::size_t kv_stride = (std::size_t)num_kv_heads * PA_HEAD_DIM;
    const int row_chunks = PA_CHUNKS << kshift;      // 16-B chunks per token (all kvpb heads)
    const int chunks = PA_TILE_TOKENS * row_chunks;  // chunks per tile, per tensor
    const int mask = row_chunks - 1;
    for (int i = tid; i < chunks; i += nthreads) {
        const int s = i >> (4 + kshift);
        const int rem = i & mask;
        const int c = (rem & (PA_CHUNKS - 1)) << 3;
        const int k = rem >> 4;
        const std::size_t goff = base + (std::size_t)s * kv_stride + (std::size_t)k * PA_HEAD_DIM + c;
        const int soff = i << 3;                     // s*kvpb*128 + k*128 + c, in halves
        pa_cp_async16(sK + soff, k_cache + goff);
        pa_cp_async16(sV + soff, v_cache + goff);
    }
}

// Online softmax over a token range, one partial per (seq, kv_head, split).
// One warp per (kv head, query head) -> the GQA group reads each K/V tile from
// shared once, and kvpb adjacent kv heads share the staged tile.
__global__ void paged_attention_kernel(const __half* __restrict__ q, const __half* __restrict__ k_cache,
                                       const __half* __restrict__ v_cache, const int* __restrict__ block_table,
                                       const int* __restrict__ seq_lens, float* __restrict__ out, int num_q_heads,
                                       int num_kv_heads, int max_pages_per_seq, float scale, int max_splits,
                                       int qhb, int kvpb, int kshift, int fuse) {
    extern __shared__ __align__(16) __half smem[];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gqa = num_q_heads / num_kv_heads;

    const int kv_local = warp / qhb;                       // kv head inside the block
    const int qh = blockIdx.z * qhb + (warp - kv_local * qhb);  // query head inside the group
    const bool wactive = (kv_local < kvpb) && (qh < gqa);

    const int kv_groups = num_kv_heads / kvpb;
    const int kv0 = (blockIdx.x % kv_groups) * kvpb;
    const int sp = blockIdx.x / kv_groups;
    const int b = blockIdx.y;

    const int len = seq_lens[b];
    const int npages = (len + PA_PAGE_SIZE - 1) / PA_PAGE_SIZE;
    // Per-sequence split count: every split covers at most PA_TARGET_PAGES pages.
    int splits_b = (npages + PA_TARGET_PAGES - 1) / PA_TARGET_PAGES;
    if (splits_b < 1) splits_b = 1;
    if (splits_b > max_splits) splits_b = max_splits;
    if (sp >= splits_b) return;                    // idle split slot: no partial, no atomic
    const int per_split = (npages + splits_b - 1) / splits_b;
    int p0 = sp * per_split;
    int p1 = p0 + per_split;
    if (p0 > npages) p0 = npages;
    if (p1 > npages) p1 = npages;
    // This split covers tokens [t0, t1); tiles are half pages, so tile j lives in
    // page p0 + j/2 at slot (j & 1) * PA_TILE_TOKENS.
    const int t0 = p0 * PA_PAGE_SIZE;
    const int t1 = min(len, p1 * PA_PAGE_SIZE);
    const int ntiles = (t1 > t0) ? ((t1 - t0 + PA_TILE_TOKENS - 1) / PA_TILE_TOKENS) : 0;
    const int* bt = block_table + (std::size_t)b * max_pages_per_seq;

    const int tstride = kvpb * PA_HEAD_DIM;        // halves per token in a stage
    const int sstride = PA_TILE_TOKENS * tstride;  // halves per stage
    __half* sK = smem;
    __half* sV = smem + PA_STAGES * sstride;
    __shared__ int s_last[2];

    const int nthreads = blockDim.x;

    // Prologue: prefetch PA_STAGES-1 tiles, one cp.async group each (empty groups
    // are committed too, so the group index always tracks the tile index). Issued
    // before q is consumed so the copy latency hides the q load.
    const int npre = (ntiles < PA_STAGES - 1) ? ntiles : (PA_STAGES - 1);
    for (int i = 0; i < PA_STAGES - 1; ++i) {
        if (i < npre)
            pa_load_tile(sK + i * sstride, sV + i * sstride, k_cache, v_cache, __ldg(bt + p0 + (i >> 1)),
                         (i & 1) * PA_TILE_TOKENS, num_kv_heads, kv0, kshift, tid, nthreads);
        pa_cp_commit();
    }

    // 4 head-dim values of this lane, held in registers for the whole block
    float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f;
    if (wactive) {
        const __half* qp = q + ((std::size_t)b * num_q_heads + (kv0 + kv_local) * gqa + qh) * PA_HEAD_DIM + lane * 4;
        const uint2 v = *reinterpret_cast<const uint2*>(qp);
        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
        const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
        q0 = a.x; q1 = a.y; q2 = c.x; q3 = c.y;
    }

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    float m = -INFINITY, l = 0.f;
    const float scale2 = scale * 1.4426950408889634f;

    int stage = 0;                        // stage holding tile i
    int lstage = PA_STAGES - 1;           // stage being filled with tile i+PA_STAGES-1
    for (int i = 0; i < ntiles; ++i) {
        // Block-table lookup for the tile we are about to prefetch, issued before
        // the cp.async wait so its latency hides behind the in-flight copies.
        const int nx = i + PA_STAGES - 1;
        const int page_next = (nx < ntiles) ? __ldg(bt + p0 + (nx >> 1)) : 0;
        // Tile i's group is complete once at most PA_STAGES-2 groups are pending.
        pa_cp_wait<PA_STAGES - 2>();
        // All warps are past the compute of tile i-1, so stage (i-1)%S is free and
        // every warp can see the data of tile i once it leaves this barrier.
        __syncthreads();

        if (nx < ntiles)
            pa_load_tile(sK + lstage * sstride, sV + lstage * sstride, k_cache, v_cache, page_next,
                         (nx & 1) * PA_TILE_TOKENS, num_kv_heads, kv0, kshift, tid, nthreads);
        pa_cp_commit();

        if (wactive) {
            const __half* Kp = sK + stage * sstride + kv_local * PA_HEAD_DIM;
            const __half* Vp = sV + stage * sstride + kv_local * PA_HEAD_DIM;
            const int tbase = t0 + i * PA_TILE_TOKENS;
            const int tvalid = min(PA_TILE_TOKENS, t1 - tbase);
            float s2[PA_TILE_TOKENS];
            float mx = -INFINITY;
            if (tvalid == PA_TILE_TOKENS) {
                // Fast path: every token of the tile is live, no masking needed.
#pragma unroll
                for (int t = 0; t < PA_TILE_TOKENS; ++t) {
                    const uint2 kk = *reinterpret_cast<const uint2*>(Kp + t * tstride + lane * 4);
                    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&kk.x));
                    const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&kk.y));
                    float dot = q0 * a.x + q1 * a.y + q2 * c.x + q3 * c.y;
                    dot += __shfl_xor_sync(0xffffffffu, dot, 16);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 8);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                    s2[t] = dot * scale2;
                    mx = fmaxf(mx, s2[t]);
                }
            } else {
#pragma unroll
                for (int t = 0; t < PA_TILE_TOKENS; ++t) {
                    float dot = 0.f;
                    if (t < tvalid) {
                        const uint2 kk = *reinterpret_cast<const uint2*>(Kp + t * tstride + lane * 4);
                        const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&kk.x));
                        const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&kk.y));
                        dot = q0 * a.x + q1 * a.y + q2 * c.x + q3 * c.y;
                    }
                    dot += __shfl_xor_sync(0xffffffffu, dot, 16);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 8);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                    s2[t] = (t < tvalid) ? (dot * scale2) : -INFINITY;
                    mx = fmaxf(mx, s2[t]);
                }
            }
            const float m_new = fmaxf(m, mx);
            const float corr = pa_exp2(m - m_new);
            acc0 *= corr; acc1 *= corr; acc2 *= corr; acc3 *= corr;
            float lsum = 0.f;
            const int tv = (tvalid == PA_TILE_TOKENS) ? PA_TILE_TOKENS : tvalid;
#pragma unroll
            for (int t = 0; t < PA_TILE_TOKENS; ++t) {
                const float p = pa_exp2(s2[t] - m_new);
                lsum += p;
                if (t < tv) {
                    const uint2 vv = *reinterpret_cast<const uint2*>(Vp + t * tstride + lane * 4);
                    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&vv.x));
                    const float2 c = __half22float2(*reinterpret_cast<const __half2*>(&vv.y));
                    acc0 += p * a.x; acc1 += p * a.y; acc2 += p * c.x; acc3 += p * c.y;
                }
            }
            l = l * corr + lsum;
            m = m_new;
        }
        stage = (stage + 1) % PA_STAGES;
        lstage = (lstage + 1) % PA_STAGES;
    }

    const int gqa_dim = gqa * PA_HEAD_DIM;
    const int stride = ((gqa_dim + 2 * gqa) + 3) & ~3;

    // Single split: nothing to exchange, write the FP32 output straight away.
    if (splits_b == 1) {
        if (wactive) {
            const float inv = (l > 0.f) ? (1.f / l) : 0.f;
            reinterpret_cast<float4*>(out)[((std::size_t)b * num_q_heads + (kv0 + kv_local) * gqa + qh) *
                                           (PA_HEAD_DIM / 4) + lane] =
                make_float4(acc0 * inv, acc1 * inv, acc2 * inv, acc3 * inv);
        }
        return;
    }

    // Publish this split's partial: acc for the group, then m and l per query head
    // (the scalars are warp-uniform, so only lane 0 stores them).
    if (wactive) {
        float* rec = g_pa_ws + ((std::size_t)(b * num_kv_heads + kv0 + kv_local) * max_splits + sp) * stride;
        reinterpret_cast<float4*>(rec)[qh * (PA_HEAD_DIM / 4) + lane] = make_float4(acc0, acc1, acc2, acc3);
        if (lane == 0) {
            rec[gqa_dim + qh] = m;
            rec[gqa_dim + gqa + qh] = l;
        }
    }
    if (!fuse) return;

    // Cross-block exchange: the last split block of each (seq, kv_head) group
    // combines the partials, so there is no second kernel and no grid-wide wait.
    if (tid == 0) {
        for (int k = 0; k < kvpb; ++k) {
            const int g = b * num_kv_heads + kv0 + k;
            const int done = pa_atom_add_release(&g_pa_count[g], 1);
            const int last = (done == splits_b - 1) ? 1 : 0;
            s_last[k] = last;
            if (last) g_pa_count[g] = 0;   // leave it clean for the next launch
        }
    }
    __syncthreads();
    if (kv_local >= kvpb || qh >= gqa || !s_last[kv_local]) return;
    asm volatile("fence.acq_rel.gpu;" ::: "memory");

    const int kv = kv0 + kv_local;
    const float* base = g_pa_ws + (std::size_t)(b * num_kv_heads + kv) * max_splits * stride;
    const float* ml = base + gqa_dim + qh;
    float mx = -INFINITY;
    for (int s = 0; s < splits_b; ++s) mx = fmaxf(mx, ml[(std::size_t)s * stride]);
    if (mx == -INFINITY) mx = 0.f;     // no live split: keep the weights at 0
    float4 tot = make_float4(0.f, 0.f, 0.f, 0.f);
    float lsum = 0.f;
    for (int s = 0; s < splits_b; ++s) {
        const float* r = base + (std::size_t)s * stride;
        const float w = pa_exp2(r[gqa_dim + qh] - mx);
        const float4 a = reinterpret_cast<const float4*>(r)[qh * (PA_HEAD_DIM / 4) + lane];
        tot.x += w * a.x;
        tot.y += w * a.y;
        tot.z += w * a.z;
        tot.w += w * a.w;
        lsum += w * r[gqa_dim + gqa + qh];
    }
    const float inv = (lsum > 0.f) ? (1.f / lsum) : 0.f;
    reinterpret_cast<float4*>(out)[((std::size_t)b * num_q_heads + kv * gqa + qh) * (PA_HEAD_DIM / 4) + lane] =
        make_float4(tot.x * inv, tot.y * inv, tot.z * inv, tot.w * inv);
}

// Fallback merge (only used if the grid has more groups than counters).
__global__ void paged_attention_merge_kernel(const int* __restrict__ seq_lens, float* __restrict__ out,
                                             int num_q_heads, int num_kv_heads, int max_splits, int max_pages_per_seq) {
    const int d = threadIdx.x;
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int gqa = num_q_heads / num_kv_heads;
    const int kv = h / gqa;
    const int gh = h - kv * gqa;
    const int len = seq_lens[b];
    const int npages = (len + PA_PAGE_SIZE - 1) / PA_PAGE_SIZE;
    int splits_b = (npages + PA_TARGET_PAGES - 1) / PA_TARGET_PAGES;
    if (splits_b < 1) splits_b = 1;
    if (splits_b > max_splits) splits_b = max_splits;
    const int gqa_dim = gqa * PA_HEAD_DIM;
    const int stride = ((gqa_dim + 2 * gqa) + 3) & ~3;
    const float* base = g_pa_ws + (std::size_t)(b * num_kv_heads + kv) * max_splits * stride;

    float mx = -INFINITY;
    for (int s = 0; s < splits_b; ++s) mx = fmaxf(mx, base[(std::size_t)s * stride + gqa_dim + gh]);
    if (mx == -INFINITY) mx = 0.f;
    float total = 0.f, lsum = 0.f;
    for (int s = 0; s < splits_b; ++s) {
        const float* rec = base + (std::size_t)s * stride;
        const float w = exp2f(rec[gqa_dim + gh] - mx);
        total += w * rec[gh * PA_HEAD_DIM + d];
        lsum += w * rec[gqa_dim + gqa + gh];
    }
    out[((std::size_t)b * num_q_heads + h) * PA_HEAD_DIM + d] = (lsum > 0.f) ? (total / lsum) : 0.f;
}

inline void launch_paged_attention(const __half* q, const __half* k_cache, const __half* v_cache,
                                   const int* block_table, const int* seq_lens, float* out, int batch,
                                   int num_q_heads, int num_kv_heads, int max_pages_per_seq, float scale,
                                   cudaStream_t stream) {
    const int gqa = num_q_heads / num_kv_heads;

    // Two adjacent kv heads per block: one warp then copies a contiguous 512-B
    // run of the cache and the block carries 2*gqa warps.
    int kvpb = 1;
    if ((num_kv_heads % 2 == 0) && gqa >= 2 && 2 * gqa <= PA_MAX_WARPS) kvpb = 2;
    int qhb = gqa;                                     // query heads per block
    if (qhb * kvpb > PA_MAX_WARPS) qhb = PA_MAX_WARPS / kvpb;
    const int hgroups = (gqa + qhb - 1) / qhb;
    int warps = qhb * kvpb;
    if (warps < PA_MIN_WARPS) warps = PA_MIN_WARPS;    // keep enough threads to feed the loader

    const int kshift = (kvpb == 2) ? 1 : 0;
    const int shmem = 2 * PA_STAGES * PA_TILE_TOKENS * kvpb * PA_HEAD_DIM * (int)sizeof(__half);

    const int groups = batch * num_kv_heads;
    const int gqa_dim = gqa * PA_HEAD_DIM;
    const int stride = ((gqa_dim + 2 * gqa) + 3) & ~3;

    // Records per group are capped by the workspace; splits themselves are chosen
    // per sequence inside the kernel (<= PA_TARGET_PAGES pages each).
    int max_splits = PA_MAX_SPLITS;
    if (groups > 0) {
        const int cap = PA_WS_FLOATS / (groups * stride);
        if (cap < max_splits) max_splits = cap;
    }
    if (max_splits < 1) max_splits = 1;

    const int fuse = (groups <= PA_MAX_GROUPS) ? 1 : 0;
    const int kv_groups = num_kv_heads / kvpb;
    const dim3 grid(kv_groups * max_splits, batch, hgroups);
    paged_attention_kernel<<<grid, warps * 32, shmem, stream>>>(q, k_cache, v_cache, block_table, seq_lens, out,
                                                                num_q_heads, num_kv_heads, max_pages_per_seq, scale,
                                                                max_splits, qhb, kvpb, kshift, fuse);
    if (!fuse) {
        const dim3 mgrid(num_q_heads, batch);
        paged_attention_merge_kernel<<<mgrid, PA_HEAD_DIM, 0, stream>>>(seq_lens, out, num_q_heads, num_kv_heads,
                                                                      max_splits, max_pages_per_seq);
    }
}
