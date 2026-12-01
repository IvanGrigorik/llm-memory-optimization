
// Paged-KV decode attention. Fully device-side work plan (no host<->device sync, no host plan
// arrays). One thread block per (sequence, KV head, token chunk); chunks are merged by a small
// second kernel. Ring-buffered cp.async pipeline: STAGES+1 buffers so the K/V writes of a stage
// never alias the buffers being read, which needs only ONE __syncthreads per 16-token stage.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace pa {

constexpr int PAGE = 16;
constexpr int HD = 128;
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ float ex2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__device__ __forceinline__ float shfl_xor_f(float x, int m) {
  float y;
  asm("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;" : "=f"(y) : "f"(x), "r"(m));
  return y;
}

// 16B async global->shared copy, predicated; zfill=true zero-fills when the predicate is false.
__device__ __forceinline__ void cpa16(void* dst, const void* src, bool pred, bool zfill) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(dst);
  if (zfill) {
    int bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n" ::"r"(s), "l"(src),
                 "r"(bytes));
  } else {
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %0, 0;\n\t@p cp.async.cg.shared.global.L2::256B "
        "[%1], [%2], 16;\n}\n" ::"r"((int)pred),
        "r"(s), "l"(src));
  }
}

__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;\n" ::); }

template <int N>
__device__ __forceinline__ void cpa_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}

struct Params {
  const __half* q;
  const __half* k;
  const __half* v;
  const int* bt;
  const int* lens;
  float* out;
  float* po;   // [batch*nch][nqh][HD] partial (unnormalised) weighted V
  float* pmd;  // [batch*nch][nqh][2]  partial (m, d)
  int batch, nqh, nkv, max_pages, nch, cpg;
  int spage, sn;  // strides in halves: page stride, token stride
  float scl;      // sm_scale * log2(e)
};

// ------------------------------------------------------------------ decode kernel
template <int GROUP, int STAGES, int BDZ, bool FINAL>
__global__ void __launch_bounds__(16 * GROUP * BDZ) paged_attention_kernel(
    const __grid_constant__ Params p) {
  constexpr int BDX = 16;
  constexpr int VEC = 8;
  constexpr int BDY = GROUP;
  constexpr int NT = BDX * BDY * BDZ;
  constexpr int R = BDY * BDZ;   // tokens per stage
  constexpr int NB = STAGES + 1;
  constexpr int KVW = R * HD;    // halves per ring buffer

  const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
  const int tid = tx + BDX * (ty + BDY * tz);
  const int kvh = blockIdx.x;
  const int c = blockIdx.y;
  const int b = blockIdx.z;

  const int L = __ldg(p.lens + b);
  const int t0 = c * p.cpg * PAGE;
  if (t0 >= L) return;
  const int ntok = min(L - t0, p.cpg * PAGE);
  // this block holds the whole sequence -> write the final output, no partial state at all
  const bool whole = (t0 == 0 && ntok == L);
  const int npgc = (ntok + PAGE - 1) >> 4;
  const int btbase = b * p.max_pages + c * p.cpg;
  const int sn = p.sn;
  const int qh = kvh * GROUP + ty;

  extern __shared__ uint8_t smem[];
  __half* ksm = (__half*)smem;
  __half* vsm = ksm + NB * KVW;
  float* obuf = (float*)ksm;  // epilogue scratch, reuses the (dead) K/V space
  // page indices of this chunk, cached in shared memory: one global block-table read per chunk
  // instead of one per 16-token stage (which also serialised the cp.async address computation).
  unsigned int* pgsm = (unsigned int*)(vsm + NB * KVW);
  float* mdsm = (float*)(pgsm + p.cpg);

  float qv[VEC];
  {
    int4 raw = __ldg((const int4*)(p.q + (size_t)b * (p.nqh * HD) + (size_t)qh * HD + tx * VEC));
    const __half2* hh = (const __half2*)&raw;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float2 f = __half22float2(hh[i]);
      qv[2 * i] = f.x;
      qv[2 * i + 1] = f.y;
    }
  }

  const int slot = tz * BDY + ty;
  const int ltoff = slot * HD + tx * VEC;
  const unsigned int lane = (unsigned int)(kvh * HD + tx * VEC);

  for (int i = tid; i < npgc; i += NT) {
    const int pg = __ldg(p.bt + btbase + i);
    pgsm[i] = (unsigned int)(pg > 0 ? pg : 0) * (unsigned int)p.spage;
  }
  __syncthreads();

  // prefetch the first STAGES stages
#pragma unroll
  for (int s = 0; s < STAGES; ++s) {
    const int lt = s * R + slot;
    const bool pred = (lt < ntok);
    const int lpg = min(lt >> 4, npgc - 1);
    const unsigned int off = pgsm[lpg] + (unsigned int)(lt & 15) * (unsigned int)sn + lane;
    cpa16(ksm + s * KVW + ltoff, p.k + off, pred, false);
    cpa16(vsm + s * KVW + ltoff, p.v + off, pred, true);
    cpa_commit();
  }

  float ov[VEC];
#pragma unroll
  for (int i = 0; i < VEC; ++i) ov[i] = 0.f;
  float m = -INFINITY, d = 0.f;

  const int nit = (ntok + R - 1) / R;

  for (int it = 0; it < nit; ++it) {
    const int st = it % NB;
    cpa_wait<STAGES - 1>();
    __syncthreads();

    float s[BDY];
    const float mprev = m;
    const __half* kb = ksm + st * KVW + tz * BDY * HD + tx * VEC;
#pragma unroll
    for (int j = 0; j < BDY; ++j) {
      int4 raw = *(const int4*)(kb + j * HD);
      const __half2* hh = (const __half2*)&raw;
      float acc = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(hh[i]);
        acc = fmaf(qv[2 * i], f.x, acc);
        acc = fmaf(qv[2 * i + 1], f.y, acc);
      }
#pragma unroll
      for (int o = BDX / 2; o > 0; o >>= 1) acc += shfl_xor_f(acc, o);
      const int lt = it * R + tz * BDY + j;
      s[j] = (lt < ntok) ? acc * p.scl : -INFINITY;
      m = fmaxf(m, s[j]);
    }
    const float msc = fmaxf(m, -3.402823466e38f);
    const float osc = ex2f(mprev - msc);
    d *= osc;
#pragma unroll
    for (int j = 0; j < BDY; ++j) {
      s[j] = ex2f(s[j] - msc);
      d += s[j];
    }
#pragma unroll
    for (int i = 0; i < VEC; ++i) ov[i] *= osc;

    const __half* vb = vsm + st * KVW + tz * BDY * HD + tx * VEC;
#pragma unroll
    for (int j = 0; j < BDY; ++j) {
      int4 raw = *(const int4*)(vb + j * HD);
      const __half2* hh = (const __half2*)&raw;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 f = __half22float2(hh[i]);
        ov[2 * i] = fmaf(s[j], f.x, ov[2 * i]);
        ov[2 * i + 1] = fmaf(s[j], f.y, ov[2 * i + 1]);
      }
    }

    // refill the ring slot that was consumed STAGES stages ago
    {
      const int s2 = (it + STAGES) % NB;
      const int lt = (it + STAGES) * R + slot;
      const bool pred = (lt < ntok);
      const int lpg = min(lt >> 4, npgc - 1);
      const unsigned int off = pgsm[lpg] + (unsigned int)(lt & 15) * (unsigned int)sn + lane;
      cpa16(ksm + s2 * KVW + ltoff, p.k + off, pred, false);
      cpa16(vsm + s2 * KVW + ltoff, p.v + off, pred, true);
      cpa_commit();
    }
  }
  cpa_wait<0>();
  __syncthreads();

  if (BDZ > 1) {
#pragma unroll
    for (int i = 0; i < VEC; ++i) obuf[(tz * BDY + ty) * HD + tx * VEC + i] = ov[i];
    if (tx == 0) {
      mdsm[(tz * BDY + ty) * 2] = m;
      mdsm[(tz * BDY + ty) * 2 + 1] = d;
    }
    __syncthreads();
    if (tz == 0) {
      float m0 = m, d0 = d;
#pragma unroll
      for (int z = 1; z < BDZ; ++z) {
        const float mz = mdsm[(z * BDY + ty) * 2], dz = mdsm[(z * BDY + ty) * 2 + 1];
        const float mn = fmaxf(m0, mz);
        const float f0 = (m0 == -INFINITY) ? 0.f : ex2f(m0 - mn);
        const float fz = (mz == -INFINITY) ? 0.f : ex2f(mz - mn);
        d0 = d0 * f0 + dz * fz;
#pragma unroll
        for (int i = 0; i < VEC; ++i)
          ov[i] = ov[i] * f0 + obuf[(z * BDY + ty) * HD + tx * VEC + i] * fz;
        m0 = mn;
      }
      m = m0;
      d = d0;
    }
  }

  if (tz == 0) {
    if (FINAL || whole) {
      const float rcp = (d > 0.f) ? (1.f / d) : 0.f;
      float* dst = p.out + ((size_t)b * p.nqh + qh) * HD + tx * VEC;
      *(float4*)(dst) = make_float4(ov[0] * rcp, ov[1] * rcp, ov[2] * rcp, ov[3] * rcp);
      *(float4*)(dst + 4) = make_float4(ov[4] * rcp, ov[5] * rcp, ov[6] * rcp, ov[7] * rcp);
    } else {
      const size_t idx = (size_t)(b * p.nch + c) * p.nqh + qh;
      float* dst = p.po + idx * HD + tx * VEC;
      *(float4*)(dst) = make_float4(ov[0], ov[1], ov[2], ov[3]);
      *(float4*)(dst + 4) = make_float4(ov[4], ov[5], ov[6], ov[7]);
      if (tx == 0) *(float2*)(p.pmd + idx * 2) = make_float2(m, d);
    }
  }
}

// ------------------------------------------------------------------ merge kernel
template <int GROUP>
__global__ void merge_kernel(const __grid_constant__ Params p) {
  constexpr int BDX = 16;
  constexpr int VEC = 8;
  const int tx = threadIdx.x, ty = threadIdx.y;
  const int b = blockIdx.x, kvh = blockIdx.y;
  const int qh = kvh * GROUP + ty;
  const int L = __ldg(p.lens + b);
  if (L <= p.cpg * PAGE) return;  // single-chunk sequence: already final in out
  float ov[VEC];
#pragma unroll
  for (int i = 0; i < VEC; ++i) ov[i] = 0.f;
  float m = -INFINITY, d = 0.f;
  for (int c = 0; c < p.nch; ++c) {
    if (c * p.cpg * PAGE >= L) break;
    const size_t idx = (size_t)(b * p.nch + c) * p.nqh + qh;
    const float2 md = *(const float2*)(p.pmd + idx * 2);
    const float* src = p.po + idx * HD + tx * VEC;
    const float4 s0 = *(const float4*)src;
    const float4 s1 = *(const float4*)(src + 4);
    const float mn = fmaxf(m, md.x);
    const float f0 = (m == -INFINITY) ? 0.f : ex2f(m - mn);
    const float f1 = (md.x == -INFINITY) ? 0.f : ex2f(md.x - mn);
    d = d * f0 + md.y * f1;
    ov[0] = ov[0] * f0 + s0.x * f1;
    ov[1] = ov[1] * f0 + s0.y * f1;
    ov[2] = ov[2] * f0 + s0.z * f1;
    ov[3] = ov[3] * f0 + s0.w * f1;
    ov[4] = ov[4] * f0 + s1.x * f1;
    ov[5] = ov[5] * f0 + s1.y * f1;
    ov[6] = ov[6] * f0 + s1.z * f1;
    ov[7] = ov[7] * f0 + s1.w * f1;
    m = mn;
  }
  const float rcp = (d > 0.f) ? (1.f / d) : 0.f;
  float* dst = p.out + ((size_t)b * p.nqh + qh) * HD + tx * VEC;
  *(float4*)(dst) = make_float4(ov[0] * rcp, ov[1] * rcp, ov[2] * rcp, ov[3] * rcp);
  *(float4*)(dst + 4) = make_float4(ov[4] * rcp, ov[5] * rcp, ov[6] * rcp, ov[7] * rcp);
}

// ------------------------------------------------------------------ host side
struct Workspace {
  float* po = nullptr;
  float* pmd = nullptr;
  size_t cap = 0;
};

inline Workspace& ws() {
  static Workspace w;
  return w;
}

inline void ensure_ws(size_t items, int nqh) {
  Workspace& w = ws();
  if (items <= w.cap) return;
  if (w.po) {
    cudaFree(w.po);
    w.po = nullptr;
    w.pmd = nullptr;
    w.cap = 0;
  }
  size_t n = items * (size_t)nqh;
  void* ptr = nullptr;
  if (cudaMalloc(&ptr, n * (HD + 2) * sizeof(float)) != cudaSuccess)
    throw std::runtime_error("paged_attention workspace allocation failed");
  w.po = (float*)ptr;
  w.pmd = w.po + n * HD;
  w.cap = items;
}

template <int GROUP>
inline int resident_blocks(int num_sm) {
  constexpr int BDX = 16;
  constexpr int BDY = GROUP;
  constexpr int STAGES = 1;
  constexpr int BDZ = (8 / GROUP) > 0 ? (8 / GROUP) : 1;
  constexpr int NT = BDX * BDY * BDZ;
  constexpr int NB = STAGES + 1;
  constexpr int KVW = BDY * BDZ * HD;
  const size_t smem = (size_t)(2 * NB * KVW * sizeof(__half)) +
                      (size_t)(BDY * BDZ * 2 * sizeof(float)) + (size_t)128 * sizeof(unsigned int);
  auto kern = paged_attention_kernel<GROUP, STAGES, BDZ, false>;
  static int cached = 0;
  if (cached == 0) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    int bps = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, kern, NT, smem);
    cached = (bps > 0 ? bps : 1) * num_sm;
  }
  return cached;
}

template <int GROUP, bool FINAL>
inline cudaError_t launch_decode(const Params& p, int num_sm, cudaStream_t stream) {
  constexpr int BDX = 16;
  constexpr int BDY = GROUP;
  constexpr int STAGES = 1;
  constexpr int BDZ = (8 / GROUP) > 0 ? (8 / GROUP) : 1;
  constexpr int R = BDY * BDZ;
  constexpr int NT = BDX * BDY * BDZ;
  constexpr int NB = STAGES + 1;
  constexpr int KVW = R * HD;

  size_t smem = (size_t)(2 * NB * KVW * sizeof(__half)) +
                (size_t)(BDY * BDZ * 2 * sizeof(float)) + (size_t)p.cpg * sizeof(unsigned int);
  auto kern = paged_attention_kernel<GROUP, STAGES, BDZ, FINAL>;

  static int cached_bps = 0;
  static size_t cached_smem = 0;
  if (cached_smem != smem) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    int bps = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, kern, NT, smem);
    cached_bps = bps > 0 ? bps : 1;
    cached_smem = smem;
  }
  (void)cached_bps;
  dim3 grid(p.nkv, p.nch, p.batch), block(BDX, BDY, BDZ);
  kern<<<grid, block, smem, stream>>>(p);
  return cudaGetLastError();
}

}  // namespace pa

inline void launch_paged_attention(const __half* q, const __half* k_cache, const __half* v_cache,
                                   const int* block_table, const int* seq_lens, float* out, int batch,
                                   int num_q_heads, int num_kv_heads, int max_pages_per_seq,
                                   float scale, cudaStream_t stream) {
  static int num_sm = 0;
  if (num_sm == 0) {
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, dev);
    if (num_sm <= 0) num_sm = 1;
  }
  const int group = num_q_heads / num_kv_heads;
  // Wave-aligned chunking: pick the number of chunks per sequence so the grid is (close to) an
  // integer number of full waves, which removes the ragged tail where part of the GPU idles.
  int resident = 0;
#define PA_RES(N)     \
  case N:             \
    resident = pa::resident_blocks<N>(num_sm); \
    break;
  switch (group) {
    PA_RES(1) PA_RES(2) PA_RES(3) PA_RES(4) PA_RES(6) PA_RES(8) PA_RES(16)
    default: resident = 9 * num_sm; break;
  }
#undef PA_RES
  if (resident < 1) resident = num_sm;
  const int base_blocks = num_kv_heads * batch;  // blocks per chunk level
  int nch = 1;
  {
    double best = 1e30;
    for (int n = 1; n <= 16; ++n) {
      const long long blocks = (long long)n * base_blocks;
      const long long waves = (blocks + resident - 1) / resident;
      const double waste = (double)(waves * resident - blocks) / (double)resident;
      const double score = waste + 0.02 * (n - 1);  // prefer fewer, longer chunks on ties
      if (score < best) { best = score; nch = n; }
    }
  }
  if (nch > max_pages_per_seq) nch = max_pages_per_seq;
  if (nch < 1) nch = 1;
  int cpg = (max_pages_per_seq + nch - 1) / nch;
  if (cpg < 1) cpg = 1;
  const bool final_only = (nch == 1);
  if (!final_only) pa::ensure_ws((size_t)batch * nch, num_q_heads);

  pa::Params p;
  p.q = q;
  p.k = k_cache;
  p.v = v_cache;
  p.bt = block_table;
  p.lens = seq_lens;
  p.out = out;
  p.po = final_only ? nullptr : pa::ws().po;
  p.pmd = final_only ? nullptr : pa::ws().pmd;
  p.batch = batch;
  p.nqh = num_q_heads;
  p.nkv = num_kv_heads;
  p.max_pages = max_pages_per_seq;
  p.nch = nch;
  p.cpg = cpg;
  p.spage = pa::PAGE * num_kv_heads * pa::HD;
  p.sn = num_kv_heads * pa::HD;
  p.scl = scale * pa::LOG2E;

  cudaError_t st = cudaSuccess;
#define PA_CASE(N)                                              \
  case N:                                                       \
    st = final_only ? pa::launch_decode<N, true>(p, num_sm, stream) \
                    : pa::launch_decode<N, false>(p, num_sm, stream); \
    break;
  switch (group) {
    PA_CASE(1)
    PA_CASE(2)
    PA_CASE(3)
    PA_CASE(4)
    PA_CASE(6)
    PA_CASE(8)
    PA_CASE(16)
    default:
      throw std::runtime_error("Unsupported GQA group size");
  }
#undef PA_CASE
  if (st != cudaSuccess) throw std::runtime_error(cudaGetErrorString(st));
  if (!final_only) {
    dim3 grid2(batch, num_kv_heads), block2(16, group, 1);
#define PA_MERGE(N)                                                        \
  case N:                                                                  \
    pa::merge_kernel<N><<<grid2, block2, 0, stream>>>(p);                   \
    break;
    switch (group) {
      PA_MERGE(1)
      PA_MERGE(2)
      PA_MERGE(3)
      PA_MERGE(4)
      PA_MERGE(6)
      PA_MERGE(8)
      PA_MERGE(16)
      default:
        break;
    }
#undef PA_MERGE
  }
}
