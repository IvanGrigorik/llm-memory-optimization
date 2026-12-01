
// Paged-KV decode attention (FlashInfer-style). Fully device-side work plan: no host<->device
// sync, no host plan arrays, 2 kernel launches per call.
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

// 16B async global->shared copy, predicated (zero-fill or skip).
__device__ __forceinline__ void cpa16(void* dst, const void* src, bool pred, bool zfill) {
  uint32_t s = (uint32_t)__cvta_generic_to_shared(dst);
  if (zfill) {
    int bytes = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" ::"r"(s), "l"(src),
                 "r"(bytes));
  } else {
    asm volatile(
        "{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %0, 0;\n\t@p cp.async.cg.shared.global.L2::128B "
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
  float* po;   // [nitems][nqh][HD]  partial (unnormalised) weighted V
  float* pmd;  // [nitems][nqh][2]   partial (m, d)
  int batch, nqh, nkv, max_pages, nch, cpg, nitems;
  int spage, sn;  // strides in halves: page stride, token stride
  float scl;      // sm_scale * log2(e)
};

// ------------------------------------------------------------------ decode kernel
template <int GROUP, int STAGES, int TILE, int BDZ>
__global__ void paged_attention_kernel(const __grid_constant__ Params p) {
  constexpr int BDX = 16;
  constexpr int VEC = 8;
  constexpr int BDY = GROUP;
  constexpr int NT = BDX * BDY * BDZ;
  constexpr int SLAB = TILE * BDY;   // tokens per tz slab
  constexpr int TOK = SLAB * BDZ;    // tokens per stage

  const int tx = threadIdx.x, ty = threadIdx.y, tz = threadIdx.z;
  const int tid = tx + BDX * (ty + BDY * tz);
  const int kvh = blockIdx.y;

  extern __shared__ uint8_t smem[];
  __half* ksm = (__half*)smem;
  __half* vsm = ksm + STAGES * TOK * HD;
  uint64_t* poff = (uint64_t*)(vsm + STAGES * TOK * HD);
  float* mdsm = (float*)(poff + p.cpg);
  float* obuf = (float*)ksm;  // reused as float scratch in the epilogue

  const int qh = kvh * GROUP + ty;
  const int cpg = p.cpg;
  const int sn = p.sn;

  for (int item = blockIdx.x; item < p.nitems; item += gridDim.x) {
    const int b = item / p.nch;
    const int c = item - b * p.nch;
    const int L = __ldg(p.lens + b);
    const int t0 = c * cpg * PAGE;
    if (t0 >= L) continue;
    const int ntok = min(L - t0, cpg * PAGE);
    const int npg = (ntok + PAGE - 1) / PAGE;

    for (int i = tid; i < npg; i += NT) {
      int pg = __ldg(p.bt + b * p.max_pages + c * cpg + i);
      poff[i] = (uint64_t)(pg > 0 ? pg : 0) * (uint64_t)p.spage + (uint64_t)(kvh * HD);
    }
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
    __syncthreads();

    float ov[VEC];
#pragma unroll
    for (int i = 0; i < VEC; ++i) ov[i] = 0.f;
    float m = -INFINITY, d = 0.f;

    const int nit = (ntok + TOK - 1) / TOK;

    // prefetch first STAGES stages
#pragma unroll
    for (int s = 0; s < STAGES; ++s) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const bool isk = (half == 0);
        __half* base = (isk ? ksm : vsm) + (s % STAGES) * (TOK * HD);
        const __half* gsrc = isk ? p.k : p.v;
#pragma unroll
        for (int j = 0; j < TILE; ++j) {
          const int slot = (j * BDZ + tz) * BDY + ty;
          const int lt = s * TOK + slot;
          const bool pred = (lt < ntok);
          int pg = lt >> 4;
          if (pg >= npg) pg = npg - 1;
          const uint64_t off = poff[pg] + (uint64_t)(lt & 15) * (uint64_t)sn + (uint64_t)(tx * VEC);
          cpa16(base + slot * HD + tx * VEC, gsrc + off, pred, !isk);
        }
        cpa_commit();
      }
    }

    for (int it = 0; it < nit; ++it) {
      const int st = it % STAGES;
      cpa_wait<2 * STAGES - 1>();
      __syncthreads();
      // ---- QK ----
      float s[SLAB];
      float mprev = m;
      const __half* kb = ksm + (st * TOK + tz * SLAB) * HD + tx * VEC;
#pragma unroll
      for (int j = 0; j < SLAB; ++j) {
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
        for (int off = BDX / 2; off > 0; off >>= 1) acc += shfl_xor_f(acc, off);
        const int lt = it * TOK + tz * SLAB + j;
        s[j] = (lt < ntok) ? acc * p.scl : -INFINITY;
        m = fmaxf(m, s[j]);
      }
      const float msc = fmaxf(m, -3.402823466e38f);
      const float osc = ex2f(mprev - msc);
      d *= osc;
#pragma unroll
      for (int j = 0; j < SLAB; ++j) {
        s[j] = ex2f(s[j] - msc);
        d += s[j];
      }
#pragma unroll
      for (int i = 0; i < VEC; ++i) ov[i] *= osc;
      __syncthreads();
      {
        const int lt0 = (it + STAGES) * TOK;
        __half* base = ksm + (st * TOK) * HD;
#pragma unroll
        for (int j = 0; j < TILE; ++j) {
          const int slot = (j * BDZ + tz) * BDY + ty;
          const int lt = lt0 + slot;
          const bool pred = (lt < ntok);
          int pg = lt >> 4;
          if (pg >= npg) pg = npg - 1;
          const uint64_t off = poff[pg] + (uint64_t)(lt & 15) * (uint64_t)sn + (uint64_t)(tx * VEC);
          cpa16(base + slot * HD + tx * VEC, p.k + off, pred, false);
        }
        cpa_commit();
      }
      // ---- PV ----
      cpa_wait<2 * STAGES - 1>();
      __syncthreads();
      const __half* vb = vsm + (st * TOK + tz * SLAB) * HD + tx * VEC;
#pragma unroll
      for (int j = 0; j < SLAB; ++j) {
        int4 raw = *(const int4*)(vb + j * HD);
        const __half2* hh = (const __half2*)&raw;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float2 f = __half22float2(hh[i]);
          ov[2 * i] = fmaf(s[j], f.x, ov[2 * i]);
          ov[2 * i + 1] = fmaf(s[j], f.y, ov[2 * i + 1]);
        }
      }
      __syncthreads();
      {
        const int lt0 = (it + STAGES) * TOK;
        __half* base = vsm + (st * TOK) * HD;
#pragma unroll
        for (int j = 0; j < TILE; ++j) {
          const int slot = (j * BDZ + tz) * BDY + ty;
          const int lt = lt0 + slot;
          const bool pred = (lt < ntok);
          int pg = lt >> 4;
          if (pg >= npg) pg = npg - 1;
          const uint64_t off = poff[pg] + (uint64_t)(lt & 15) * (uint64_t)sn + (uint64_t)(tx * VEC);
          cpa16(base + slot * HD + tx * VEC, p.v + off, pred, true);
        }
        cpa_commit();
      }
    }
    cpa_wait<0>();
    __syncthreads();

    // ---- merge tz slabs in-block ----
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
      const size_t idx = (size_t)item * p.nqh + qh;
      float* dst = p.po + idx * HD + tx * VEC;
      *(float4*)(dst) = make_float4(ov[0], ov[1], ov[2], ov[3]);
      *(float4*)(dst + 4) = make_float4(ov[4], ov[5], ov[6], ov[7]);
      if (tx == 0) *(float2*)(p.pmd + idx * 2) = make_float2(m, d);
    }
    __syncthreads();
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
  float ov[VEC];
#pragma unroll
  for (int i = 0; i < VEC; ++i) ov[i] = 0.f;
  float m = -INFINITY, d = 0.f;
  for (int c = 0; c < p.nch; ++c) {
    const int t0 = c * p.cpg * PAGE;
    if (t0 >= L) break;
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
inline cudaError_t run_group(const Params& p, int num_sm, cudaStream_t stream) {
  constexpr int BDX = 16;
  constexpr int BDY = GROUP;
  constexpr int BDZ = (128 / (16 * GROUP)) > 0 ? (128 / (16 * GROUP)) : 1;
  constexpr int TILE = (32 / (BDY * BDZ)) > 0 ? (32 / (BDY * BDZ)) : 1;
  constexpr int TOK = TILE * BDY * BDZ;
  constexpr int NT = BDX * BDY * BDZ;
  constexpr int STAGES = 2;

  size_t smem = (size_t)(2 * STAGES * TOK * HD * sizeof(__half)) + p.cpg * sizeof(uint64_t) +
                2 * BDZ * BDY * sizeof(float);
  auto kern = paged_attention_kernel<GROUP, STAGES, TILE, BDZ>;

  static int cached_bps = 0;
  static size_t cached_smem = 0;
  if (cached_smem != smem) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    int bps = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&bps, kern, NT, smem);
    cached_bps = bps > 0 ? bps : 1;
    cached_smem = smem;
  }
  int cap = cached_bps * num_sm / p.nkv;
  if (cap < 1) cap = 1;
  int gx;
  if (p.nitems <= cap) {
    gx = p.nitems;
  } else {
    int W = (p.nitems + cap - 1) / cap;
    gx = (p.nitems + W - 1) / W;
  }
  if (gx < 1) gx = 1;
  dim3 grid(gx, p.nkv), block(BDX, BDY, BDZ);
  kern<<<grid, block, smem, stream>>>(p);
  dim3 grid2(p.batch, p.nkv), block2(BDX, BDY, 1);
  merge_kernel<GROUP><<<grid2, block2, 0, stream>>>(p);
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
  int cpg = 64;  // tokens per chunk = cpg * 16
  while (cpg < max_pages_per_seq && (long long)batch * ((max_pages_per_seq + cpg - 1) / cpg) > 4096)
    cpg *= 2;
  const int nch = (max_pages_per_seq + cpg - 1) / cpg;
  const int nitems = batch * nch;
  if (nitems > 0) pa::ensure_ws((size_t)nitems, num_q_heads);

  pa::Params p;
  p.q = q;
  p.k = k_cache;
  p.v = v_cache;
  p.bt = block_table;
  p.lens = seq_lens;
  p.out = out;
  p.po = pa::ws().po;
  p.pmd = pa::ws().pmd;
  p.batch = batch;
  p.nqh = num_q_heads;
  p.nkv = num_kv_heads;
  p.max_pages = max_pages_per_seq;
  p.nch = nch;
  p.cpg = cpg;
  p.nitems = nitems;
  p.spage = pa::PAGE * num_kv_heads * pa::HD;
  p.sn = num_kv_heads * pa::HD;
  p.scl = scale * pa::LOG2E;

  cudaError_t st = cudaSuccess;
#define PA_CASE(N)                    \
  case N:                             \
    st = pa::run_group<N>(p, num_sm, stream); \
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
}
