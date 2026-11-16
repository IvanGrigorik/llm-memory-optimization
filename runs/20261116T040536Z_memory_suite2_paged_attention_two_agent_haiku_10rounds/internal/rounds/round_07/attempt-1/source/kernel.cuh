#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

constexpr int PA_PAGE_SIZE = 16;
constexpr int PA_HEAD_DIM = 128;
constexpr int PA_GT = 4;                  // query heads of a group sharing one K/V stream per block
constexpr int PA_THREADS = 128;           // 8 half-warps; each streams tokens, 16 lanes x 8 dims
constexpr int PA_HW = PA_THREADS / 16;
constexpr int PA_TILE = 32;               // tokens per pipeline stage (4 per half-warp)
constexpr int PA_STAGES = 3;              // cp.async ring depth
constexpr int PA_STAGE_BYTES = 2 * PA_TILE * PA_HEAD_DIM * 2;  // K tile + V tile = 16 KB
constexpr int PA_PAGE_OFF = PA_STAGES * PA_STAGE_BYTES;        // page ids of the split follow the ring
constexpr int PA_CHUNK_MIN = 512;         // tokens per split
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

__device__ __forceinline__ void pa_cp16(void* smem_dst, const void* gsrc, bool valid) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    const int sz = valid ? 16 : 0;  // src-size 0 zero-fills the destination
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(gsrc), "r"(sz) : "memory");
}

__device__ __forceinline__ void pa_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void pa_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// Grid (num_kv_heads * ceil(group/4), batch, splits). Each block streams one split of one sequence
// once for up to 4 query heads sharing a KV head (GQA reuse). K/V tiles go through a 3-stage cp.async
// ring; each thread copies exactly the rows it later reads, so no block barrier is needed in the loop.
__global__ void __launch_bounds__(PA_THREADS)
paged_attention_kernel(const __half* __restrict__ q, const __half* __restrict__ k_cache,
                       const __half* __restrict__ v_cache, const int* __restrict__ block_table,
                       const int* __restrict__ seq_lens, int num_q_heads, int num_kv_heads, int group,
                       int max_pages_per_seq, float scale, int chunk, int splits) {
    extern __shared__ __align__(16) unsigned char pa_smem[];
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

    float m[PA_GT], l[PA_GT], acc[PA_GT][8];
#pragma unroll
    for (int g = 0; g < PA_GT; ++g) {
        m[g] = -INFINITY;
        l[g] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[g][j] = 0.0f;
    }

    // Stage this split's page ids once in shared memory.
    int* pg = reinterpret_cast<int*>(pa_smem + PA_PAGE_OFF);
    const int* bt = block_table + (size_t)b * max_pages_per_seq;
    const int pbase = c0 / PA_PAGE_SIZE;
    const int npages = (ntok + PA_PAGE_SIZE - 1) / PA_PAGE_SIZE;
    for (int i = tid; i < npages; i += PA_THREADS) pg[i] = bt[pbase + i];
    __syncthreads();

    const int ntiles = (ntok + PA_TILE - 1) / PA_TILE;
    // Issue the cp.async copies of tile j into ring stage j % PA_STAGES; always commit to keep group counting uniform.
    auto issue = [&](int j) {
        if (j < ntiles) {
            unsigned char* st = pa_smem + (j % PA_STAGES) * PA_STAGE_BYTES;
            const int T = j * PA_TILE;
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int i = hw + 8 * u;
                const int t = T + i;
                const bool v = t < ntok;
                const int tt = v ? t : 0;
                const int page = pg[tt / PA_PAGE_SIZE];
                const size_t row = ((size_t)page * PA_PAGE_SIZE + tt % PA_PAGE_SIZE) * num_kv_heads + kvh;
                const size_t off = row * PA_HEAD_DIM + 8 * lane16;
                pa_cp16(st + i * (PA_HEAD_DIM * 2) + lane16 * 16, k_cache + off, v);
                pa_cp16(st + PA_TILE * PA_HEAD_DIM * 2 + i * (PA_HEAD_DIM * 2) + lane16 * 16, v_cache + off, v);
            }
        }
        pa_commit();
    };

    issue(0);
    issue(1);
    for (int j = 0; j < ntiles; ++j) {
        issue(j + 2);
        pa_wait<2>();  // tile j has landed for this thread
        const unsigned char* st = pa_smem + (j % PA_STAGES) * PA_STAGE_BYTES;
        const uint4* ks = reinterpret_cast<const uint4*>(st);
        const uint4* vs = reinterpret_cast<const uint4*>(st + PA_TILE * PA_HEAD_DIM * 2);
        const int T = j * PA_TILE;
        uint4 kr[4], vr[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int i = hw + 8 * u;
            kr[u] = ks[i * 16 + lane16];
            vr[u] = vs[i * 16 + lane16];
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const bool vd = (T + hw + 8 * u) < ntok;
            float kf[8], vf[8];
            pa_unpack8(kr[u], kf);
            float dot[PA_GT];
#pragma unroll
            for (int g = 0; g < PA_GT; ++g) {
                dot[g] = 0.0f;
#pragma unroll
                for (int j2 = 0; j2 < 8; ++j2) dot[g] = fmaf(qf[g][j2], kf[j2], dot[g]);
            }
#pragma unroll
            for (int g = 0; g < PA_GT; ++g) {
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) dot[g] += __shfl_xor_sync(0xffffffffu, dot[g], off);
            }
            if (vd) {
                pa_unpack8(vr[u], vf);
#pragma unroll
                for (int g = 0; g < PA_GT; ++g) {
                    const float s = dot[g] * scale;
                    const float mn = fmaxf(m[g], s);
                    const float c = expf(m[g] - mn);
                    const float p = expf(s - mn);
                    l[g] = l[g] * c + p;
#pragma unroll
                    for (int j2 = 0; j2 < 8; ++j2) acc[g][j2] = fmaf(acc[g][j2], c, p * vf[j2]);
                    m[g] = mn;
                }
            }
        }
    }

    // Drain all copies before the pipeline area is reused for the merge.
    pa_wait<0>();
    __syncthreads();

    // Merge the 8 half-warps of this block into one partial per head.
    // Dim d is stored at position d + d/32 (skewed) so the column writes and reads are bank-conflict-free.
    float* sacc = reinterpret_cast<float*>(pa_smem);
    float* sm = sacc + PA_HW * PA_GT * PA_SRS;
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
        for (int w = 0; w < PA_HW; ++w) M = fmaxf(M, sm[w * PA_GT + g]);
        float A = 0.0f, L = 0.0f;
        for (int w = 0; w < PA_HW; ++w) {
            const float e = expf(sm[w * PA_GT + g] - M);
            A = fmaf(sacc[(w * PA_GT + g) * PA_SRS + dpos], e, A);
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
    const size_t smem = (size_t)PA_PAGE_OFF + (size_t)(chunk / PA_PAGE_SIZE) * sizeof(int);
    cudaFuncSetAttribute(paged_attention_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    const dim3 grid(num_kv_heads * ngrp, batch, splits);
    paged_attention_kernel<<<grid, PA_THREADS, smem, stream>>>(q, k_cache, v_cache, block_table, seq_lens,
                                                               num_q_heads, num_kv_heads, group, max_pages_per_seq,
                                                               scale, chunk, splits);
    const dim3 cgrid(num_q_heads, batch);
    paged_attention_combine_kernel<<<cgrid, PA_HEAD_DIM, 0, stream>>>(seq_lens, out, num_q_heads, splits, chunk);
}
