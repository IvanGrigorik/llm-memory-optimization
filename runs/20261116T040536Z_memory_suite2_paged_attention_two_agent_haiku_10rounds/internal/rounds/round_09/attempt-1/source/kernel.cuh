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
constexpr int PA_MAXPG = 64;              // page ids staged in shared memory per split (chunk <= 1024)
constexpr int PA_REC = PA_HEAD_DIM + 2;   // partial record: acc[128], m, l
constexpr int PA_SRS = 137;               // padded merge-row stride (conflict-free column writes/reads)
constexpr std::size_t PA_SCRATCH_FLOATS = 8650752;  // covers 64 x 32 heads x 32 splits x 130

__device__ float g_pa_scratch[PA_SCRATCH_FLOATS];

__device__ __forceinline__ void pa_unpack8(const uint4& v, float* f) {
    const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 t = __half22float2(h[i]);
        f[2 * i] = t.x;
        f[2 * i + 1] = t.y;
    }
}

// Issues the K/V loads of tile `it` (4 tokens per half-warp) into registers.
// Page ids come from shared memory when staged, so no dependent global block-table load.
__device__ __forceinline__ void pa_load_tile(int it, int hw, int lane16, int ntok, int c0, int kvh,
                                             int num_kv_heads, const int* __restrict__ bt, const int* spage,
                                             bool stage, const __half* __restrict__ k_cache,
                                             const __half* __restrict__ v_cache, uint4 (&kr)[PA_UNROLL],
                                             uint4 (&vr)[PA_UNROLL], bool (&vd)[PA_UNROLL]) {
    const int base = hw + it * PA_HW * PA_UNROLL;
#pragma unroll
    for (int u = 0; u < PA_UNROLL; ++u) {
        const int i = base + PA_HW * u;
        vd[u] = i < ntok;
        const int ii = vd[u] ? i : 0;
        const int page = stage ? spage[ii / PA_PAGE_SIZE] : bt[(c0 + ii) / PA_PAGE_SIZE];
        const int t = c0 + ii;
        const size_t row = ((size_t)page * PA_PAGE_SIZE + t % PA_PAGE_SIZE) * num_kv_heads + kvh;
        const size_t off = row * PA_HEAD_DIM + 8 * lane16;
        kr[u] = *reinterpret_cast<const uint4*>(k_cache + off);
        vr[u] = *reinterpret_cast<const uint4*>(v_cache + off);
    }
}

// Grid (num_kv_heads * ceil(group/4), batch, splits). Each block streams one split of one sequence
// once for up to 4 query heads sharing a KV head (GQA reuse) with 16-byte loads, and writes an
// unnormalized partial (acc, m, l) per head to scratch. The next tile is loaded into registers
// before the current tile is computed.
__global__ void __launch_bounds__(PA_THREADS)
paged_attention_kernel(const __half* __restrict__ q, const __half* __restrict__ k_cache,
                       const __half* __restrict__ v_cache, const int* __restrict__ block_table,
                       const int* __restrict__ seq_lens, int num_q_heads, int num_kv_heads, int group,
                       int max_pages_per_seq, float scale, int chunk, int splits) {
    const int tid = threadIdx.x, lane16 = tid & 15, hw = tid >> 4;
    const int ngrp = (group + PA_GT - 1) / PA_GT;
    const int kvh = blockIdx.x / ngrp, grp = blockIdx.x % ngrp;
    const int b = blockIdx.y, split = blockIdx.z;
    const int len = seq_lens[b];
    const int c0 = split * chunk;
    if (c0 >= len) return;
    const int ntok = min(len, c0 + chunk) - c0;
    const int* bt = block_table + (size_t)b * max_pages_per_seq;

    __shared__ int spage[PA_MAXPG];
    const bool stage = chunk <= PA_MAXPG * PA_PAGE_SIZE;
    if (stage) {
        const int npg = (ntok + PA_PAGE_SIZE - 1) / PA_PAGE_SIZE;
        for (int p = tid; p < npg; p += PA_THREADS) spage[p] = bt[c0 / PA_PAGE_SIZE + p];
    }

    float qf[PA_GT][8];
    bool ok[PA_GT];
#pragma unroll
    for (int g = 0; g < PA_GT; ++g) {
        const int hq = grp * PA_GT + g;
        ok[g] = hq < group;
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
    __syncthreads();  // page ids staged

    uint4 kc[PA_UNROLL], vc[PA_UNROLL];
    bool vdc[PA_UNROLL];
    if (niter > 0) pa_load_tile(0, hw, lane16, ntok, c0, kvh, num_kv_heads, bt, spage, stage, k_cache, v_cache, kc, vc, vdc);

    for (int it = 0; it < niter; ++it) {
        uint4 kn[PA_UNROLL], vn[PA_UNROLL];
        bool vdn[PA_UNROLL];
        if (it + 1 < niter)
            pa_load_tile(it + 1, hw, lane16, ntok, c0, kvh, num_kv_heads, bt, spage, stage, k_cache, v_cache, kn, vn, vdn);
#pragma unroll
        for (int u = 0; u < PA_UNROLL; ++u) {
            float kf[8], vf[8];
            pa_unpack8(kc[u], kf);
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
            if (vdc[u]) {
                pa_unpack8(vc[u], vf);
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
        if (it + 1 < niter) {
#pragma unroll
            for (int u = 0; u < PA_UNROLL; ++u) {
                kc[u] = kn[u];
                vc[u] = vn[u];
                vdc[u] = vdn[u];
            }
        }
    }

    // Merge the 8 half-warps of this block into one partial per head.
    // Dim d is stored at position d + d/32 (skewed) so the column writes and reads are bank-conflict-free.
    __shared__ float sacc[PA_HW * PA_GT * PA_SRS];
    __shared__ float sm[PA_HW][PA_GT], sl[PA_HW][PA_GT];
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

// Combines the per-split partials of each (sequence, query head) into the normalized FP32 output.
__global__ void paged_attention_combine_kernel(const int* __restrict__ seq_lens, float* __restrict__ out,
                                               int num_q_heads, int splits, int chunk) {
    const int h = blockIdx.x, b = blockIdx.y, d = threadIdx.x;
    const int len = seq_lens[b];
    const int ns = (len + chunk - 1) / chunk;
    const size_t idx0 = (size_t)(b * num_q_heads + h) * splits;
    float M = -INFINITY;
    for (int s = 0; s < ns; ++s) M = fmaxf(M, g_pa_scratch[(idx0 + s) * PA_REC + PA_HEAD_DIM]);
    float A = 0.0f, L = 0.0f;
    for (int s = 0; s < ns; ++s) {
        const float* r = g_pa_scratch + (idx0 + s) * PA_REC;
        const float e = expf(r[PA_HEAD_DIM] - M);
        A = fmaf(r[d], e, A);
        L = fmaf(r[PA_HEAD_DIM + 1], e, L);
    }
    out[((size_t)b * num_q_heads + h) * PA_HEAD_DIM + d] = ns > 0 ? A / L : 0.0f;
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
    paged_attention_kernel<<<grid, PA_THREADS, 0, stream>>>(q, k_cache, v_cache, block_table, seq_lens,
                                                            num_q_heads, num_kv_heads, group, max_pages_per_seq,
                                                            scale, chunk, splits);
    const dim3 cgrid(num_q_heads, batch);
    paged_attention_combine_kernel<<<cgrid, PA_HEAD_DIM, 0, stream>>>(seq_lens, out, num_q_heads, splits, chunk);
}
