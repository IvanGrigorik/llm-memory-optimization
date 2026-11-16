#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

constexpr int PA_PAGE_SIZE = 16;
constexpr int PA_HEAD_DIM = 128;
constexpr int PA_GT = 4;                  // query heads of a group sharing one K/V stream per block
constexpr int PA_THREADS = 128;           // 8 half-warps; each streams tokens, 16 lanes x 8 dims
constexpr int PA_HW = PA_THREADS / 16;
constexpr int PA_UNROLL = 4;              // tokens in flight per half-warp
constexpr int PA_CHUNK_MIN = 512;         // tokens per split
constexpr int PA_REC = PA_HEAD_DIM + 2;   // partial record: acc[128], m, l
constexpr int PA_SRS = 137;               // padded merge-row stride (conflict-free column writes/reads)
constexpr std::size_t PA_SCRATCH_FLOATS = 8650752;  // covers 64 x 32 heads x 32 splits x 130
constexpr int PA_COUNTERS = 65536;        // per (batch, kv head, head group) arrival counters

__device__ float g_pa_scratch[PA_SCRATCH_FLOATS];
__device__ unsigned int g_pa_counters[PA_COUNTERS];

__device__ __forceinline__ void pa_unpack8(const uint4& v, float* f) {
    const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 t = __half22float2(h[i]);
        f[2 * i] = t.x;
        f[2 * i + 1] = t.y;
    }
}

// Grid (num_kv_heads * ceil(group/4), batch, splits). Each block streams one split of one sequence
// once for up to 4 query heads sharing a KV head, writes an unnormalized partial per head to scratch,
// then the last-arriving block of each (sequence, kv head, head group) merges all splits into the output.
__global__ void __launch_bounds__(PA_THREADS)
paged_attention_kernel(const __half* __restrict__ q, const __half* __restrict__ k_cache,
                       const __half* __restrict__ v_cache, const int* __restrict__ block_table,
                       const int* __restrict__ seq_lens, float* __restrict__ out, int num_q_heads,
                       int num_kv_heads, int group, int max_pages_per_seq, float scale, int chunk, int splits) {
    const int tid = threadIdx.x, lane16 = tid & 15, hw = tid >> 4;
    const int ngrp = (group + PA_GT - 1) / PA_GT;
    const int kvh = blockIdx.x / ngrp, grp = blockIdx.x % ngrp;
    const int b = blockIdx.y, split = blockIdx.z;
    const int len = seq_lens[b];
    const int c0 = split * chunk;

    __shared__ float sacc[PA_HW * PA_GT * PA_SRS];
    __shared__ float sm[PA_HW][PA_GT], sl[PA_HW][PA_GT];
    __shared__ unsigned int s_last;

    bool ok[PA_GT];
#pragma unroll
    for (int g = 0; g < PA_GT; ++g) ok[g] = grp * PA_GT + g < group;

    if (c0 < len) {
        const int ntok = min(len, c0 + chunk) - c0;

        float qf[PA_GT][8];
#pragma unroll
        for (int g = 0; g < PA_GT; ++g) {
            const int hq = grp * PA_GT + g;
            uint4 qv = make_uint4(0, 0, 0, 0);
            if (ok[g]) {
                const int qh = kvh * group + hq;
                qv = *reinterpret_cast<const uint4*>(q + ((size_t)b * num_q_heads + qh) * PA_HEAD_DIM + 8 * lane16);
            }
            pa_unpack8(qv, qf[g]);
        }

        float m[PA_GT], l[PA_GT], acc[PA_GT][8];
#pragma unroll
        for (int g = 0; g < PA_GT; ++g) {
            m[g] = -INFINITY;
            l[g] = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[g][j] = 0.0f;
        }

        // Uniform trip count across the block so the full-warp shuffles below never sit in divergent code.
        const int niter = (ntok + PA_HW * PA_UNROLL - 1) / (PA_HW * PA_UNROLL);
        const int* bt = block_table + (size_t)b * max_pages_per_seq;
        for (int it = 0; it < niter; ++it) {
            const int base = hw + it * PA_HW * PA_UNROLL;
            uint4 kr[PA_UNROLL], vr[PA_UNROLL];
            bool vd[PA_UNROLL];
#pragma unroll
            for (int u = 0; u < PA_UNROLL; ++u) {
                const int i = base + PA_HW * u;
                vd[u] = i < ntok;
                const int t = c0 + (vd[u] ? i : 0);
                const int page = bt[t / PA_PAGE_SIZE];
                const size_t row = ((size_t)page * PA_PAGE_SIZE + t % PA_PAGE_SIZE) * num_kv_heads + kvh;
                const size_t off = row * PA_HEAD_DIM + 8 * lane16;
                kr[u] = *reinterpret_cast<const uint4*>(k_cache + off);
                vr[u] = *reinterpret_cast<const uint4*>(v_cache + off);
            }
#pragma unroll
            for (int u = 0; u < PA_UNROLL; ++u) {
                float kf[8], vf[8];
                pa_unpack8(kr[u], kf);
                float dot[PA_GT];
#pragma unroll
                for (int g = 0; g < PA_GT; ++g) {
                    dot[g] = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) dot[g] = fmaf(qf[g][j], kf[j], dot[g]);
                }
#pragma unroll
                for (int g = 0; g < PA_GT; ++g) {
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) dot[g] += __shfl_xor_sync(0xffffffffu, dot[g], off);
                }
                if (vd[u]) {
                    pa_unpack8(vr[u], vf);
#pragma unroll
                    for (int g = 0; g < PA_GT; ++g) {
                        const float s = dot[g] * scale;
                        const float mn = fmaxf(m[g], s);
                        const float c = expf(m[g] - mn);
                        const float p = expf(s - mn);
                        l[g] = l[g] * c + p;
#pragma unroll
                        for (int j = 0; j < 8; ++j) acc[g][j] = fmaf(acc[g][j], c, p * vf[j]);
                        m[g] = mn;
                    }
                }
            }
        }

        // Merge the 8 half-warps of this block into one partial per head (skewed, bank-conflict-free).
        if (lane16 == 0) {
#pragma unroll
            for (int g = 0; g < PA_GT; ++g) {
                sm[hw][g] = m[g];
                sl[hw][g] = l[g];
            }
        }
#pragma unroll
        for (int g = 0; g < PA_GT; ++g) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int dim = 8 * lane16 + j;
                sacc[(hw * PA_GT + g) * PA_SRS + dim + (dim >> 5)] = acc[g][j];
            }
        }
        __syncthreads();

        const int d = tid;
        const int dpos = d + (d >> 5);
        for (int g = 0; g < PA_GT; ++g) {
            if (!ok[g]) continue;
            float M = -INFINITY;
            for (int w = 0; w < PA_HW; ++w) M = fmaxf(M, sm[w][g]);
            float A = 0.0f, L = 0.0f;
            for (int w = 0; w < PA_HW; ++w) {
                const float e = expf(sm[w][g] - M);
                A = fmaf(sacc[(w * PA_GT + g) * PA_SRS + dpos], e, A);
                L = fmaf(sl[w][g], e, L);
            }
            const int qh = kvh * group + grp * PA_GT + g;
            float* rec = g_pa_scratch + ((size_t)(b * num_q_heads + qh) * splits + split) * PA_REC;
            rec[d] = A;
            if (d == 0) {
                rec[PA_HEAD_DIM] = M;
                rec[PA_HEAD_DIM + 1] = L;
            }
        }
    }

    // Publish this block's partials; the last block to arrive for this (b, kv head, group) combines.
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned int idx = (unsigned int)blockIdx.y * gridDim.x + blockIdx.x;
        const unsigned int prev = atomicAdd(&g_pa_counters[idx], 1u);
        s_last = (prev == (unsigned int)(splits - 1)) ? 1u : 0u;
        if (s_last) g_pa_counters[idx] = 0u;  // reset for the next launch
    }
    __syncthreads();
    if (s_last == 0u) return;
    __threadfence();

    const int d = tid;
    const int ns = (len + chunk - 1) / chunk;
#pragma unroll 1
    for (int g = 0; g < PA_GT; ++g) {
        if (!ok[g]) continue;
        const int qh = kvh * group + grp * PA_GT + g;
        const size_t base = (size_t)(b * num_q_heads + qh) * splits;
        float M = -INFINITY;
        for (int s = 0; s < ns; ++s) M = fmaxf(M, __ldcg(g_pa_scratch + (base + s) * PA_REC + PA_HEAD_DIM));
        float A = 0.0f, L = 0.0f;
        for (int s = 0; s < ns; ++s) {
            const float* r = g_pa_scratch + (base + s) * PA_REC;
            const float e = expf(__ldcg(r + PA_HEAD_DIM) - M);
            A = fmaf(__ldcg(r + d), e, A);
            L = fmaf(__ldcg(r + PA_HEAD_DIM + 1), e, L);
        }
        out[((size_t)b * num_q_heads + qh) * PA_HEAD_DIM + d] = ns > 0 ? A / L : 0.0f;
    }
}

inline void launch_paged_attention(const __half* q, const __half* k_cache, const __half* v_cache,
                                   const int* block_table, const int* seq_lens, float* out, int batch,
                                   int num_q_heads, int num_kv_heads, int max_pages_per_seq, float scale,
                                   cudaStream_t stream) {
    const int group = num_q_heads / num_kv_heads;
    const int ngrp = (group + PA_GT - 1) / PA_GT;
    const long long maxtok = (long long)max_pages_per_seq * PA_PAGE_SIZE;
    int chunk = PA_CHUNK_MIN;
    int splits = (int)((maxtok + chunk - 1) / chunk);
    if (splits < 1) splits = 1;
    while ((double)batch * num_q_heads * splits * PA_REC > (double)PA_SCRATCH_FLOATS) {
        chunk *= 2;
        splits = (int)((maxtok + chunk - 1) / chunk);
        if (splits < 1) splits = 1;
    }
    const dim3 grid(num_kv_heads * ngrp, batch, splits);
    paged_attention_kernel<<<grid, PA_THREADS, 0, stream>>>(q, k_cache, v_cache, block_table, seq_lens, out,
                                                            num_q_heads, num_kv_heads, group, max_pages_per_seq,
                                                            scale, chunk, splits);
}
