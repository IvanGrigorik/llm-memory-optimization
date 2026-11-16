// Paged-KV decode attention.
// Round 9 (built on round 8):
//  * Uncoalesced access: a block stages two adjacent KV heads (kvpb = 2) with a
//    shared layout [token][kv][dim], so one warp's 32 x 16-B cp.async copies form
//    a single contiguous 512-B cache run instead of two 256-B runs 2 KB apart.
//    The split's block-table entries are prefetched into shared memory with one
//    coalesced load, so the per-tile page id is a shared broadcast instead of a
//    scattered 4-B global load in the copy-issue path.
//  * Producer-consumer: 4 stages of 4-token tiles (16 KB) with wait_group(2), so
//    three 4-KB tile copies stay in flight during compute. 2 kv x 4 q warps = 256
//    threads keeps 6 blocks / 48 warps / 72 KB of tiles in flight per SM (the
//    round-8 budget) while halving the barrier count per byte; the page id of the
//    tile being issued is known before the wait.
// Kept: 16-B cp.async staging with GQA reuse, per-sequence split count,
// atom.add.release publish with the in-kernel elected merge, float4 partials.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

constexpr int PA_PAGE_SIZE = 16;   // tokens per KV page
constexpr int PA_HEAD_DIM = 128;   // head dimension
constexpr int PA_TILE_TOKENS = 4;  // tokens staged per pipeline stage
constexpr int PA_STAGES = 4;       // 4-stage tile pipeline (3 tiles in flight)
constexpr int PA_TILES_PER_PAGE = PA_PAGE_SIZE / PA_TILE_TOKENS;  // 4
constexpr int PA_CHUNKS = PA_HEAD_DIM / 8;                        // 16-B chunks per row
constexpr int PA_KVPB = 2;                                        // KV heads per block (max)
constexpr int PA_MAX_WARPS = 8;                                   // warps per block
constexpr int PA_MAX_THREADS = PA_MAX_WARPS * 32;
constexpr int PA_WARPS_Q_MIN = 2;                                 // warps per KV head, min
constexpr int PA_BT_SHARED = 32;                                  // block-table entries in smem
constexpr int PA_WS_FLOATS = 10 << 20;                            // 40 MB split-partial workspace
constexpr int PA_MAX_GROUPS = 1 << 16;                            // (seq, kv_head) counters
constexpr int PA_TARGET_PAGES = 32;                               // pages per split item
constexpr int PA_MAX_SPLITS = 32;                                 // cap on splits per group
static_assert(PA_PAGE_SIZE % PA_TILE_TOKENS == 0, "tile must divide the page");
static_assert(PA_KVPB * PA_WARPS_Q_MIN <= PA_MAX_WARPS, "warp budget");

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

// Release-ordered counter bump: orders this block's partial stores before the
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

// Page id of tile nx: shared-memory broadcast for the prefetched range, global
// fallback when a split spans more pages than the shared table holds.
__device__ __forceinline__ int pa_page_of(const int* __restrict__ bt, const int* s_bt, int p0, int nbts, int nx) {
    const int pj = nx / PA_TILES_PER_PAGE;
    return (pj < nbts) ? s_bt[pj] : __ldg(bt + p0 + pj);
}

// Stage PA_TILE_TOKENS token rows of K and V for kvpb adjacent KV heads into
// shared memory as [token][kv][dim]. The staged heads are adjacent in the cache
// (layout [page][token][kv][dim]), so one warp's copies cover one 512-B run. K
// and V share one index space, so the copies spread over all threads. Page id
// and in-page slot are passed in, so issuing never depends on a global load.
__device__ __forceinline__ void pa_load_tile(__half* sK, __half* sV, const __half* __restrict__ k_cache,
                                             const __half* __restrict__ v_cache, int page, int slot,
                                             int num_kv_heads, int kv0, int kvpb, int tid, int nthreads) {
    const int per_tok = kvpb * PA_CHUNKS;                 // chunks per token row (all staged heads)
    const int nchunk = PA_TILE_TOKENS * per_tok;          // chunks per tensor per tile
    const std::size_t base = (((std::size_t)page * PA_PAGE_SIZE + slot) * num_kv_heads + kv0) * PA_HEAD_DIM;
    const std::size_t kv_stride = (std::size_t)num_kv_heads * PA_HEAD_DIM;
    for (int i = tid; i < 2 * nchunk; i += nthreads) {
        const bool isv = (i >= nchunk);
        const int j = isv ? (i - nchunk) : i;
        const int s = j / per_tok;
        const int r = j - s * per_tok;
        const int koff = r / PA_CHUNKS;
        const int c = (r - koff * PA_CHUNKS) * 8;
        const std::size_t goff = base + (std::size_t)s * kv_stride + (std::size_t)koff * PA_HEAD_DIM + c;
        const int soff = (s * kvpb + koff) * PA_HEAD_DIM + c;
        pa_cp_async16((isv ? sV : sK) + soff, (isv ? v_cache : k_cache) + goff);
    }
}

// Online softmax over a token range, one partial per (seq, kv_head, split).
// One warp per query head of the kvpb staged KV heads -> the GQA group reads each
// K/V tile from shared memory once.
__global__ void __launch_bounds__(PA_MAX_THREADS)
paged_attention_kernel(const __half* __restrict__ q, const __half* __restrict__ k_cache,
                       const __half* __restrict__ v_cache, const int* __restrict__ block_table,
                       const int* __restrict__ seq_lens, float* __restrict__ out, int num_q_heads,
                       int num_kv_heads, int max_pages_per_seq, float scale, int max_splits,
                       int hgroups, int fuse, int kvpb, int warps_q) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nthreads = blockDim.x;
    const int gqa = num_q_heads / num_kv_heads;
    const int nkv_blocks = (num_kv_heads + kvpb - 1) / kvpb;
    const int b = blockIdx.y;
    const int kb = blockIdx.x % nkv_blocks;
    const int sp = blockIdx.x / nkv_blocks;
    const int kv0 = kb * kvpb;
    const int kvoff = warp / warps_q;          // staged KV head served by this warp
    const int qh = warp - kvoff * warps_q;     // query head slot inside the GQA group
    const int gh = blockIdx.z * warps_q + qh;  // global query head inside the group
    const int kv = kv0 + kvoff;
    const bool active = (gh < gqa) && (kv < num_kv_heads);
    const int tstride = kvpb * PA_HEAD_DIM;    // shared stride between staged tokens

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
    const int nbt = p1 - p0;                       // block-table entries this split needs
    // This split covers tokens [t0, t1); tiles are quarter pages, so tile j lives
    // in page p0 + j/4 at slot (j % 4) * PA_TILE_TOKENS.
    const int t0 = p0 * PA_PAGE_SIZE;
    const int t1 = min(len, p1 * PA_PAGE_SIZE);
    const int ntiles = (t1 > t0) ? ((t1 - t0 + PA_TILE_TOKENS - 1) / PA_TILE_TOKENS) : 0;
    const int* bt = block_table + (std::size_t)b * max_pages_per_seq;

    __shared__ __align__(16) __half sK[PA_STAGES][PA_KVPB * PA_TILE_TOKENS * PA_HEAD_DIM];
    __shared__ __align__(16) __half sV[PA_STAGES][PA_KVPB * PA_TILE_TOKENS * PA_HEAD_DIM];
    __shared__ int s_bt[PA_BT_SHARED];
    __shared__ int s_last[PA_KVPB];

    // Coalesced block-table prefetch: one 128-B load per block instead of a
    // scattered 4-B load per tile per warp.
    const int nbts = (nbt < PA_BT_SHARED) ? nbt : PA_BT_SHARED;
    for (int j = tid; j < nbts; j += nthreads) s_bt[j] = __ldg(bt + p0 + j);
    __syncthreads();

    // Prologue: prefetch PA_STAGES-1 tiles, one cp.async group each (empty groups
    // are committed too, so the group index always tracks the tile index). Issued
    // before q is consumed so the copy latency hides the q load.
    const int npre = (ntiles < PA_STAGES - 1) ? ntiles : (PA_STAGES - 1);
    for (int i = 0; i < PA_STAGES - 1; ++i) {
        if (i < npre)
            pa_load_tile(sK[i], sV[i], k_cache, v_cache, pa_page_of(bt, s_bt, p0, nbts, i),
                         (i % PA_TILES_PER_PAGE) * PA_TILE_TOKENS, num_kv_heads, kv0, kvpb, tid, nthreads);
        pa_cp_commit();
    }

    // 4 head-dim values of this lane, held in registers for the whole block
    float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f;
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

    int stage = 0;                        // stage holding tile i
    int lstage = PA_STAGES - 1;           // stage being filled with tile i+PA_STAGES-1
    for (int i = 0; i < ntiles; ++i) {
        // Page id for the tile we are about to prefetch, resolved before the
        // cp.async wait so it never sits on the copy-issue path.
        const int nx = i + PA_STAGES - 1;
        int page_next = 0;
        if (nx < ntiles) page_next = pa_page_of(bt, s_bt, p0, nbts, nx);
        // Tile i's group is complete once at most PA_STAGES-2 groups are pending.
        pa_cp_wait<PA_STAGES - 2>();
        // All warps are past the compute of tile i-1, so stage (i-1)%S is free and
        // every warp can see the data of tile i once it leaves this barrier.
        __syncthreads();

        if (nx < ntiles)
            pa_load_tile(sK[lstage], sV[lstage], k_cache, v_cache, page_next,
                         (nx % PA_TILES_PER_PAGE) * PA_TILE_TOKENS, num_kv_heads, kv0, kvpb, tid, nthreads);
        pa_cp_commit();

        if (active) {
            const __half* Kb = sK[stage] + kvoff * PA_HEAD_DIM;
            const __half* Vb = sV[stage] + kvoff * PA_HEAD_DIM;
            const int tbase = t0 + i * PA_TILE_TOKENS;
            const int tvalid = min(PA_TILE_TOKENS, t1 - tbase);
            float s2[PA_TILE_TOKENS];
            float mx = -INFINITY;
            if (tvalid == PA_TILE_TOKENS) {
                // Fast path: every token of the tile is live, no masking needed.
#pragma unroll
                for (int t = 0; t < PA_TILE_TOKENS; ++t) {
                    const uint2 kk = *reinterpret_cast<const uint2*>(Kb + t * tstride + lane * 4);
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
                        const uint2 kk = *reinterpret_cast<const uint2*>(Kb + t * tstride + lane * 4);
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
                    const uint2 vv = *reinterpret_cast<const uint2*>(Vb + t * tstride + lane * 4);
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
    const int kvc = (kv < num_kv_heads) ? kv : (num_kv_heads - 1);
    const int grp = b * num_kv_heads + kvc;

    // Single split: nothing to exchange, write the FP32 output straight away.
    if (splits_b == 1) {
        if (active) {
            const float inv = (l > 0.f) ? (1.f / l) : 0.f;
            reinterpret_cast<float4*>(out)[((std::size_t)b * num_q_heads + kv * gqa + gh) * (PA_HEAD_DIM / 4) + lane] =
                make_float4(acc0 * inv, acc1 * inv, acc2 * inv, acc3 * inv);
        }
        return;
    }

    // Publish this split's partial: acc for the group, then m and l per query head.
    float* rec = g_pa_ws + ((std::size_t)grp * max_splits + sp) * stride;
    if (active) {
        reinterpret_cast<float4*>(rec)[gh * (PA_HEAD_DIM / 4) + lane] = make_float4(acc0, acc1, acc2, acc3);
        rec[gqa_dim + gh] = m;
        rec[gqa_dim + gqa + gh] = l;
    }
    if (!fuse) return;

    // Cross-block exchange: the last block of each (seq, kv_head) group combines
    // the partials, so there is no second kernel and no grid-wide wait. One
    // counter per staged KV head; every block contributes splits_b * hgroups
    // bumps because each query-head group is a separate block.
    const int nkv_here = (num_kv_heads - kv0 < kvpb) ? (num_kv_heads - kv0) : kvpb;
    const int expect = splits_b * hgroups;
    if (tid < PA_KVPB) s_last[tid] = 0;
    __syncthreads();
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    if (tid < nkv_here) {
        const int g2 = b * num_kv_heads + kv0 + tid;
        const int done = pa_atom_add_release(&g_pa_count[g2], 1);
        if (done == expect - 1) {
            s_last[tid] = 1;
            g_pa_count[g2] = 0;   // leave it clean for the next launch
        }
    }
    __syncthreads();
    if (!s_last[kvoff]) return;
    asm volatile("fence.acq_rel.gpu;" ::: "memory");

    // The elected block merges every query head of its KV head.
    const float* base = g_pa_ws + (std::size_t)grp * max_splits * stride;
    for (int h2 = qh; h2 < gqa; h2 += warps_q) {
        const float* ml = base + gqa_dim + h2;
        float mx = -INFINITY;
        for (int s = 0; s < splits_b; ++s) mx = fmaxf(mx, ml[(std::size_t)s * stride]);
        if (mx == -INFINITY) mx = 0.f;     // no live split: keep the weights at 0
        float4 tot = make_float4(0.f, 0.f, 0.f, 0.f);
        float lsum = 0.f;
        for (int s = 0; s < splits_b; ++s) {
            const float* r = base + (std::size_t)s * stride;
            const float w = pa_exp2(r[gqa_dim + h2] - mx);
            const float4 a = reinterpret_cast<const float4*>(r)[h2 * (PA_HEAD_DIM / 4) + lane];
            tot.x += w * a.x;
            tot.y += w * a.y;
            tot.z += w * a.z;
            tot.w += w * a.w;
            lsum += w * r[gqa_dim + gqa + h2];
        }
        const float inv = (lsum > 0.f) ? (1.f / lsum) : 0.f;
        reinterpret_cast<float4*>(out)[((std::size_t)b * num_q_heads + kv * gqa + h2) * (PA_HEAD_DIM / 4) + lane] =
            make_float4(tot.x * inv, tot.y * inv, tot.z * inv, tot.w * inv);
    }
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
        const float* r = base + (std::size_t)s * stride;
        const float w = exp2f(r[gqa_dim + gh] - mx);
        total += w * r[gh * PA_HEAD_DIM + d];
        lsum += w * r[gqa_dim + gqa + gh];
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
    // Two adjacent KV heads per block when the head count allows it: that is what
    // turns each warp's copies into one contiguous 512-B run.
    const int kvpb = (num_kv_heads % 2 == 0) ? PA_KVPB : 1;
    int warps_q = gqa;
    const int wmax = PA_MAX_WARPS / kvpb;
    if (warps_q > wmax) warps_q = wmax;
    if (warps_q < PA_WARPS_Q_MIN) warps_q = PA_WARPS_Q_MIN;   // enough threads to feed the loader
    const int hgroups = (gqa + warps_q - 1) / warps_q;
    const int nkv_blocks = num_kv_heads / kvpb;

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
    const dim3 grid(nkv_blocks * max_splits, batch, hgroups);
    paged_attention_kernel<<<grid, kvpb * warps_q * 32, 0, stream>>>(q, k_cache, v_cache, block_table, seq_lens, out,
                                                                    num_q_heads, num_kv_heads, max_pages_per_seq,
                                                                    scale, max_splits, hgroups, fuse, kvpb, warps_q);
    if (!fuse) {
        const dim3 mgrid(num_q_heads, batch);
        paged_attention_merge_kernel<<<mgrid, PA_HEAD_DIM, 0, stream>>>(seq_lens, out, num_q_heads, num_kv_heads,
                                                                      max_splits, max_pages_per_seq);
    }
}
