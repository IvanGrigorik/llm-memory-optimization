#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

constexpr int PA_PAGE_SIZE = 16;
constexpr int PA_HEAD_DIM = 128;
constexpr int PA_GT = 4;                  // query heads of a group sharing one K/V stream per block
constexpr int PA_THREADS = 128;           // 8 half-warps; each streams tokens, 16 lanes x 8 dims
constexpr int PA_HW = PA_THREADS / 16;
constexpr int PA_TILE = 32;               // tokens per pipeline stage (2 pages)
constexpr int PA_STAGES = 3;              // cp.async pipeline depth
constexpr int PA_MAX_PAGES = 128;         // pages per split staged in shared memory
constexpr int PA_CHUNK_MIN = 512;         // tokens per split
constexpr int PA_REC = PA_HEAD_DIM + 2;   // partial record: acc[128], m, l
constexpr std::size_t PA_SCRATCH_FLOATS = 8650752;  // covers 64 x 32 heads x 32 splits x 130
constexpr int PA_STAGE_HALVES = PA_TILE * PA_HEAD_DIM;  // K (or V) tile of one stage
constexpr int PA_SMEM_BYTES = 2 * PA_STAGES * PA_STAGE_HALVES * 2 + PA_MAX_PAGES * 4;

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

__device__ __forceinline__ void pa_cp_async16(void* smem_ptr, const void* gptr, bool valid) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem_ptr);
    const int sz = valid ? 16 : 0;  // zero-fill when invalid
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gptr), "r"(sz) : "memory");
}
__device__ __forceinline__ void pa_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void pa_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

// Grid (num_kv_heads * ceil(group/4), batch, splits). Each block streams one split of one sequence
// once for up to 4 query heads sharing a KV head, through a 3-stage cp.async shared-memory pipeline
// so loads stay in flight while the previous tile is computed. Writes unnormalized partials.
__global__ void __launch_bounds__(PA_THREADS)
paged_attention_kernel(const __half* __restrict__ q, const __half* __restrict__ k_cache,
                       const __half* __restrict__ v_cache, const int* __restrict__ block_table,
                       const int* __restrict__ seq_lens, int num_q_heads, int num_kv_heads, int group,
                       int max_pages_per_seq, float scale, int chunk, int splits) {
    extern __shared__ __align__(16) unsigned char pa_smem_raw[];
    __half* sbuf = reinterpret_cast<__half*>(pa_smem_raw);
    int* spages = reinterpret_cast<int*>(pa_smem_raw + 2 * PA_STAGES * PA_STAGE_HALVES * sizeof(__half));

    const int tid = threadIdx.x, lane16 = tid & 15, hw = tid >> 4;
    const int ngrp = (group + PA_GT - 1) / PA_GT;
    const int kvh = blockIdx.x / ngrp, grp = blockIdx.x % ngrp;
    const int b = blockIdx.y, split = blockIdx.z;
    const int len = seq_lens[b];
    const int c0 = split * chunk;
    if (c0 >= len) return;
    const int ntok = min(len, c0 + chunk) - c0;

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

    // Stage this split's page ids in shared memory once.
    const int npages = (ntok + PA_PAGE_SIZE - 1) / PA_PAGE_SIZE;
    const int* bt = block_table + (size_t)b * max_pages_per_seq + c0 / PA_PAGE_SIZE;
    for (int p = tid; p < npages; p += PA_THREADS) spages[p] = bt[p];
    __syncthreads();

    float m[PA_GT], l[PA_GT], acc[PA_GT][8];
#pragma unroll
    for (int g = 0; g < PA_GT; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[g][j] = 0.0f;
    }

    const int ntiles = (ntok + PA_TILE - 1) / PA_TILE;

    // Issue async copies of tile j (rows of 128 halves, 16 lanes per row) into stage j % PA_STAGES.
    // Always commits one group; out-of-range tiles are zero-filled no-ops.
    auto issue = [&](int j) {
        const int s = j % PA_STAGES;
        __half* sK = sbuf + s * PA_STAGE_HALVES;
        __half* sV = sbuf + (PA_STAGES + s) * PA_STAGE_HALVES;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int r = hw + 8 * k;
            const int tl = j * PA_TILE + r;  // token index within this split
            const bool valid = tl < ntok;
            size_t off = 0;
            if (valid) {
                const int page = spages[tl / PA_PAGE_SIZE];
                const size_t row = ((size_t)page * PA_PAGE_SIZE + tl % PA_PAGE_SIZE) * num_kv_heads + kvh;
                off = row * PA_HEAD_DIM + 8 * lane16;
            }
            pa_cp_async16(sK + r * PA_HEAD_DIM + 8 * lane16, k_cache + off, valid);
            pa_cp_async16(sV + r * PA_HEAD_DIM + 8 * lane16, v_cache + off, valid);
        }
        pa_commit();
    };

#pragma unroll
    for (int j = 0; j < PA_STAGES - 1; ++j) issue(j);

    for (int it = 0; it < ntiles; ++it) {
        pa_wait<PA_STAGES - 2>();
        __syncthreads();  // tile it visible to all; stage (it-1) fully consumed
        issue(it + PA_STAGES - 1);

        const int s = it % PA_STAGES;
        const __half* sK = sbuf + s * PA_STAGE_HALVES;
        const __half* sV = sbuf + (PA_STAGES + s) * PA_STAGE_HALVES;
        uint4 kr[4], vr[4];
        bool vd[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r = hw + 8 * u;
            vd[u] = it * PA_TILE + r < ntok;
            kr[u] = *reinterpret_cast<const uint4*>(sK + r * PA_HEAD_DIM + 8 * lane16);
            vr[u] = *reinterpret_cast<const uint4*>(sV + r * PA_HEAD_DIM + 8 * lane16);
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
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
                    const float sc = dot[g] * scale;
                    const float mn = fmaxf(m[g], sc);
                    const float c = expf(m[g] - mn);
                    const float p = expf(sc - mn);
                    l[g] = l[g] * c + p;
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[g][j] = fmaf(acc[g][j], c, p * vf[j]);
                    m[g] = mn;
                }
            }
        }
    }
    pa_wait<0>();
    __syncthreads();

    // Merge the 8 half-warps of this block into one partial per head (reuses the pipeline buffer).
    float* sacc = reinterpret_cast<float*>(pa_smem_raw);  // [PA_HW][PA_GT][PA_HEAD_DIM]
    float* sm = sacc + PA_HW * PA_GT * PA_HEAD_DIM;       // [PA_HW][PA_GT]
    float* sl = sm + PA_HW * PA_GT;
    if (lane16 == 0) {
#pragma unroll
        for (int g = 0; g < PA_GT; ++g) {
            sm[hw * PA_GT + g] = m[g];
            sl[hw * PA_GT + g] = l[g];
        }
    }
#pragma unroll
    for (int g = 0; g < PA_GT; ++g) {
#pragma unroll
        for (int j = 0; j < 8; ++j) sacc[(hw * PA_GT + g) * PA_HEAD_DIM + 8 * lane16 + j] = acc[g][j];
    }
    __syncthreads();

    const int d = tid;
    for (int g = 0; g < PA_GT; ++g) {
        if (!ok[g]) continue;
        float M = -INFINITY;
        for (int w = 0; w < PA_HW; ++w) M = fmaxf(M, sm[w * PA_GT + g]);
        float A = 0.0f, L = 0.0f;
        for (int w = 0; w < PA_HW; ++w) {
            const float e = expf(sm[w * PA_GT + g] - M);
            A = fmaf(sacc[(w * PA_GT + g) * PA_HEAD_DIM + d], e, A);
            L = fmaf(sl[w * PA_GT + g], e, L);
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
    cudaFuncSetAttribute(paged_attention_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, PA_SMEM_BYTES);
    const dim3 grid(num_kv_heads * ngrp, batch, splits);
    paged_attention_kernel<<<grid, PA_THREADS, PA_SMEM_BYTES, stream>>>(q, k_cache, v_cache, block_table, seq_lens,
                                                                        num_q_heads, num_kv_heads, group,
                                                                        max_pages_per_seq, scale, chunk, splits);
    const dim3 cgrid(num_q_heads, batch);
    paged_attention_combine_kernel<<<cgrid, PA_HEAD_DIM, 0, stream>>>(seq_lens, out, num_q_heads, splits, chunk);
}
