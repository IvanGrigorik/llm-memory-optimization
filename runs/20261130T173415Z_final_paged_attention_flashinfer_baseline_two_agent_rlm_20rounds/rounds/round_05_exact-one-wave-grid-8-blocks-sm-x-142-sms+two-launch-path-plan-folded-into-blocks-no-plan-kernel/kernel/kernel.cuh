// Paged-KV decode attention: FlashInfer's batch decode kernel adapted to this benchmark's driver.
// Only this file is editable.
//
// Source: https://github.com/flashinfer-ai/flashinfer (Apache-2.0, Copyright (c) 2023 by FlashInfer team),
// commit c15d50bcb39317db9d71ad658131693b67b24183. Extracted from include/flashinfer/attention/decode.cuh
// (BatchDecodeWithPagedKVCache*), cascade.cuh (VariableLengthMergeStates), scheduler.cuh (decode plan,
// now a device kernel),
// state.cuh, page.cuh, cp_async.cuh, math.cuh, vec_dtypes.cuh, fastdiv.cuh and utils.cuh.
// Lines marked [GLUE] differ from upstream because of the driver's interface; see NOTES.md.
//
// How it works (round 0's kernel body, but there is no plan kernel and no host synchronisation:
// the decode plan is recomputed inside every block, in shared memory, by plan_chunk_size below):
//  * the plan: the smallest chunk size C (pages per chunk) whose balanced split of every sequence
//    needs at most max_chunks = max_blocks / num_kv_heads chunks. Round 3's paged_attention_plan_kernel
//    (one block on one SM) and its global chunk table / o_indptr int scratch are gone; both kernels
//    that need the plan call the same helpers, so their chunk tables agree exactly.
//  * paged_attention_kernel: static grid (max_chunks, num_kv_heads) that is exactly one resident
//    wave (8 blocks/SM x 142 SMs = 1136 blocks, pinned by __launch_bounds__ and by clamping the
//    cached occupancy query), one block per (chunk, KV head); blocks past n_chunks return. blockDim = (bdx, bdy, bdz):
//    bdx = 16 threads x 8 FP16 values cover head_dim 128, bdy = query heads sharing the KV head,
//    bdz = independent token slabs. K and V rows go global -> shared memory with cp.async (2-stage
//    pipeline), then q.K by warp shuffle and an online-softmax state (o, m, d) per thread.
//  * The partial states (tmp_v, tmp_s = log2-sum-exp), one per (chunk, KV head) item, are always
//    merged per (sequence, query head) by PersistentVariableLengthMergeStatesKernel.
#pragma once
#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cuda/cmath>
#include <cuda/std/limits>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <vector>

constexpr int PA_PAGE_SIZE = 16;  // tokens per KV page
constexpr int PA_HEAD_DIM = 128;
// [GLUE] Device-plan limits: chunk count cap (grid.x is a fixed one-wave grid) and the block cap of
// the merge kernel (its grid-stride loop covers any amount of work).
constexpr uint32_t kPA_MAX_MERGE_BLOCKS = 4096;

#define FLASHINFER_INLINE inline __attribute__((always_inline)) __device__

#define FLASHINFER_CUDA_CALL(func, ...) \
  {                                     \
    cudaError_t e = (func);             \
    if (e != cudaSuccess) {             \
      return e;                         \
    }                                   \
  }

namespace flashinfer {

namespace cg = cooperative_groups;

// ============================== utils.cuh ==============================

template <typename T1, typename T2>
__forceinline__ __device__ __host__ constexpr T1 ceil_div(const T1 x, const T2 y) noexcept {
  return (x + y - 1) / y;
}

// [GLUE] std::max is not callable from device code without nvcc's --expt-relaxed-constexpr
// (FlashInfer builds with that flag; this benchmark's build command does not have it).
template <typename T>
__host__ __device__ constexpr T constexpr_max(const T a, const T b) noexcept {
  return a > b ? a : b;
}

template <typename T>
__host__ __device__ constexpr T constexpr_min(const T a, const T b) noexcept {
  return a < b ? a : b;
}

// [GLUE] Blocks resident per SM of the decode kernel's one-exact-wave grid: 8 for its 128-thread block
// (8 * 128 threads, 8 * 9232 B of smem), 4 for the 256-thread block of GROUP_SIZE == 16 (which the
// benchmark never times). Used both as the __launch_bounds__ minimum and as the host-side clamp, so the
// register budget the compiler sees matches the grid the host launches.
constexpr uint32_t pa_wave_blocks_per_sm(uint32_t num_threads) noexcept {
  return num_threads <= 128U ? 8U : 4U;
}

// ============================== cp_async.cuh ==============================

namespace cp_async {

enum class SharedMemFillMode {
  kFillZero,  // Fill zero to shared memory when predicate is false
  kNoFill     // Do not fill zero to shared memory when predicate is false
};

enum class PrefetchMode {
  kNoPrefetch,  // Do not fetch additional data from global memory to L2
  kPrefetch     // Fetch additional data from global memory to L2
};

__device__ __forceinline__ void commit_group() {
  asm volatile("cp.async.commit_group;\n" ::);
}

template <size_t n>
__device__ __forceinline__ void wait_group() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(n));
}

template <PrefetchMode prefetch_mode, SharedMemFillMode fill_mode, typename T>
__device__ __forceinline__ void pred_load_128b(T* smem_ptr, const T* gmem_ptr, bool predicate) {
  uint32_t smem_int_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  if constexpr (fill_mode == SharedMemFillMode::kFillZero) {
    int src_in_bytes = predicate ? 16 : 0;
    if constexpr (prefetch_mode == PrefetchMode::kPrefetch) {
      asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], %2, %3;\n" ::"r"(smem_int_ptr),
                   "l"(gmem_ptr), "n"(16), "r"(src_in_bytes));
    } else {
      asm volatile("cp.async.cg.shared.global [%0], [%1], %2, %3;\n" ::"r"(smem_int_ptr),
                   "l"(gmem_ptr), "n"(16), "r"(src_in_bytes));
    }
  } else {
    if constexpr (prefetch_mode == PrefetchMode::kPrefetch) {
      asm volatile(
          "{\n"
          " .reg .pred p;\n"
          " setp.ne.b32 p, %0, 0;\n"
          " @p cp.async.cg.shared.global.L2::128B [%1], [%2], %3;\n"
          "}\n" ::"r"((int)predicate),
          "r"(smem_int_ptr), "l"(gmem_ptr), "n"(16));
    } else {
      asm volatile(
          "{\n"
          " .reg .pred p;\n"
          " setp.ne.b32 p, %0, 0;\n"
          " @p cp.async.cg.shared.global [%1], [%2], %3;\n"
          "}\n" ::"r"((int)predicate),
          "r"(smem_int_ptr), "l"(gmem_ptr), "n"(16));
    }
  }
}

template <size_t num_bits, PrefetchMode prefetch_mode, SharedMemFillMode fill_mode, typename T>
__device__ __forceinline__ void pred_load(T* smem_ptr, const T* gmem_ptr, bool predicate) {
  static_assert(num_bits == 128 || num_bits == 256, "num_bits must be 128 or 256");
  if constexpr (num_bits == 128) {
    pred_load_128b<prefetch_mode, fill_mode>(smem_ptr, gmem_ptr, predicate);
  } else {
    pred_load_128b<prefetch_mode, fill_mode>(smem_ptr, gmem_ptr, predicate);
    pred_load_128b<prefetch_mode, fill_mode>(smem_ptr + 16 / sizeof(T), gmem_ptr + 16 / sizeof(T),
                                             predicate);
  }
}

}  // namespace cp_async

using cp_async::PrefetchMode;
using cp_async::SharedMemFillMode;

// ============================== math.cuh ==============================

namespace math {

// log2(e)
constexpr float log2e = 1.44269504088896340736f;

// Masked-logit infinity (IEEE -inf); softmax consumers clamp their exponent subtrahends
// to keep (-inf) - (-inf) from producing NaN.
constexpr float inf = cuda::std::numeric_limits<float>::infinity();

__forceinline__ __device__ float ptx_exp2(float x) {
  float y;
  asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__forceinline__ __device__ float ptx_log2(float x) {
  float y;
  asm volatile("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__forceinline__ __device__ float ptx_rcp(float x) {
  float y;
  asm volatile("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}

__forceinline__ __device__ float shfl_xor_sync(float x, int lane_mask) {
  float y;
  asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;"
               : "=f"(y)
               : "f"(x), "r"(lane_mask));
  return y;
}

}  // namespace math

// ============================== vec_dtypes.cuh ==============================

template <typename dst_t, typename src_t>
struct vec_cast {
  template <size_t vec_size>
  FLASHINFER_INLINE static void cast(dst_t* dst, const src_t* src) {
#pragma unroll
    for (size_t i = 0; i < vec_size; ++i) {
      dst[i] = (dst_t)src[i];
    }
  }
};

template <>
struct vec_cast<float, half> {
  template <size_t vec_size>
  FLASHINFER_INLINE static void cast(float* dst, const half* src) {
    if constexpr (vec_size == 1) {
      dst[0] = (float)src[0];
    } else {
#pragma unroll
      for (size_t i = 0; i < vec_size / 2; ++i) {
        ((float2*)dst)[i] = __half22float2(((half2*)src)[i]);
      }
    }
  }
};

template <typename float_t, size_t vec_size>
struct vec_t {
  FLASHINFER_INLINE float_t& operator[](size_t i);
  FLASHINFER_INLINE const float_t& operator[](size_t i) const;
  FLASHINFER_INLINE void fill(float_t val);
  FLASHINFER_INLINE void load(const float_t* ptr);
  FLASHINFER_INLINE void store(float_t* ptr) const;
  template <typename T>
  FLASHINFER_INLINE void cast_from(const vec_t<T, vec_size>& src);
  template <typename T>
  FLASHINFER_INLINE void cast_load(const T* ptr);
  template <typename T>
  FLASHINFER_INLINE void cast_store(T* ptr) const;
  FLASHINFER_INLINE static void memcpy(float_t* dst, const float_t* src);
  FLASHINFER_INLINE float_t* ptr();
};

template <typename src_float_t, typename tgt_float_t, size_t vec_size>
FLASHINFER_INLINE void cast_from_impl(vec_t<tgt_float_t, vec_size>& dst,
                                      const vec_t<src_float_t, vec_size>& src) {
  vec_cast<tgt_float_t, src_float_t>::cast<vec_size>(
      dst.ptr(), const_cast<vec_t<src_float_t, vec_size>*>(&src)->ptr());
}

template <typename src_float_t, typename tgt_float_t, size_t vec_size>
FLASHINFER_INLINE void cast_load_impl(vec_t<tgt_float_t, vec_size>& dst,
                                      const src_float_t* src_ptr) {
  if constexpr (std::is_same_v<src_float_t, tgt_float_t>) {
    dst.load(src_ptr);
  } else {
    vec_t<src_float_t, vec_size> tmp;
    tmp.load(src_ptr);
    dst.cast_from(tmp);
  }
}

template <typename src_float_t, typename tgt_float_t, size_t vec_size>
FLASHINFER_INLINE void cast_store_impl(tgt_float_t* dst_ptr,
                                       const vec_t<src_float_t, vec_size>& src) {
  if constexpr (std::is_same_v<src_float_t, tgt_float_t>) {
    src.store(dst_ptr);
  } else {
    vec_t<tgt_float_t, vec_size> tmp;
    tmp.cast_from(src);
    tmp.store(dst_ptr);
  }
}

// half x 8 or more
template <size_t vec_size>
struct vec_t<half, vec_size> {
  static_assert(vec_size % 8 == 0, "Invalid vector size");
  int4 data[vec_size / 8];
  FLASHINFER_INLINE half& operator[](size_t i) { return ((half*)data)[i]; }
  FLASHINFER_INLINE const half& operator[](size_t i) const { return ((const half*)data)[i]; }
  FLASHINFER_INLINE half* ptr() { return reinterpret_cast<half*>(&data); }
  FLASHINFER_INLINE void fill(half val) {
#pragma unroll
    for (size_t i = 0; i < vec_size / 8; ++i) {
      *(half2*)(&(data[i].x)) = make_half2(val, val);
      *(half2*)(&(data[i].y)) = make_half2(val, val);
      *(half2*)(&(data[i].z)) = make_half2(val, val);
      *(half2*)(&(data[i].w)) = make_half2(val, val);
    }
  }
  FLASHINFER_INLINE void load(const half* ptr) {
#pragma unroll
    for (size_t i = 0; i < vec_size / 8; ++i) {
      data[i] = ((int4*)ptr)[i];
    }
  }
  FLASHINFER_INLINE void store(half* ptr) const {
#pragma unroll
    for (size_t i = 0; i < vec_size / 8; ++i) {
      ((int4*)ptr)[i] = data[i];
    }
  }

  template <typename T>
  FLASHINFER_INLINE void cast_from(const vec_t<T, vec_size>& src) {
    cast_from_impl(*this, src);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_load(const T* ptr) {
    cast_load_impl(*this, ptr);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_store(T* ptr) const {
    cast_store_impl(ptr, *this);
  }
  FLASHINFER_INLINE static void memcpy(half* dst, const half* src) {
#pragma unroll
    for (size_t i = 0; i < vec_size / 8; ++i) {
      ((int4*)dst)[i] = ((int4*)src)[i];
    }
  }
};

// float x 4 or more
template <size_t vec_size>
struct vec_t<float, vec_size> {
  static_assert(vec_size % 4 == 0, "Invalid vector size");
  float4 data[vec_size / 4];

  FLASHINFER_INLINE float& operator[](size_t i) { return ((float*)(data))[i]; }
  FLASHINFER_INLINE const float& operator[](size_t i) const { return ((const float*)(data))[i]; }
  FLASHINFER_INLINE float* ptr() { return reinterpret_cast<float*>(&data); }
  FLASHINFER_INLINE void fill(float val) {
#pragma unroll
    for (size_t i = 0; i < vec_size / 4; ++i) {
      data[i] = make_float4(val, val, val, val);
    }
  }
  FLASHINFER_INLINE void load(const float* ptr) {
#pragma unroll
    for (size_t i = 0; i < vec_size / 4; ++i) {
      data[i] = ((float4*)ptr)[i];
    }
  }
  FLASHINFER_INLINE void store(float* ptr) const {
#pragma unroll
    for (size_t i = 0; i < vec_size / 4; ++i) {
      ((float4*)ptr)[i] = data[i];
    }
  }
  template <typename T>
  FLASHINFER_INLINE void cast_from(const vec_t<T, vec_size>& src) {
    cast_from_impl(*this, src);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_load(const T* ptr) {
    cast_load_impl(*this, ptr);
  }
  template <typename T>
  FLASHINFER_INLINE void cast_store(T* ptr) const {
    cast_store_impl(ptr, *this);
  }
  FLASHINFER_INLINE static void memcpy(float* dst, const float* src) {
#pragma unroll
    for (size_t i = 0; i < vec_size / 4; ++i) {
      ((float4*)dst)[i] = ((float4*)src)[i];
    }
  }
};

// ============================== fastdiv.cuh ==============================

// API-compatible wrapper around cuda::fast_mod_div<uint32_t>.
struct uint_fastdiv {
  __host__ __device__ uint_fastdiv() : impl_(1), d_(0) {}

  __host__ uint_fastdiv(uint32_t d) : impl_(d ? d : 1), d_(d) {}

  __host__ __device__ __forceinline__ operator unsigned int() const { return d_; }

  __host__ __device__ __forceinline__ void divmod(uint32_t n, uint32_t& q, uint32_t& r) const {
    q = n / impl_;
    r = n - q * d_;
  }

 private:
  cuda::fast_mod_div<uint32_t> impl_;
  uint32_t d_;
};

// ============================== state.cuh ==============================

/*!
 * \brief The flashattention state.
 * \tparam vec_size The size of the vector used in o.
 */
template <size_t vec_size>
struct state_t {
  /* the weighted sum of v: exp(pre-softmax logit - m) * v / d  */
  vec_t<float, vec_size> o;
  /* maximum value of pre-softmax logits */
  float m;
  /* sum of exp(pre-softmax logits - m) */
  float d;

  __device__ __forceinline__ void init() {
    o.fill(0.f);
    m = -math::inf;
    d = 1.f;
  }

  __device__ __forceinline__ state_t() { init(); }

  __device__ __forceinline__ float get_lse() const { return m + math::ptx_log2(d); }

  /*!
   * \brief Merge the state with another state.
   * \param other_m The maximum value of pre-softmax logits of the other state.
   * \param other_d The sum of exp(pre-softmax logits - m) of the other state.
   * \param other_o The weighted sum of v of the other state.
   */
  __device__ __forceinline__ void merge(const vec_t<float, vec_size>& other_o, float other_m,
                                        float other_d) {
    float m_prev = m, d_prev = d;
    m = max(m_prev, other_m);
    // max() drops the NaN from merging two empty states ((-inf) - (-inf)).
    float f1 = math::ptx_exp2(max(m_prev - m, -math::inf));
    float f2 = math::ptx_exp2(max(other_m - m, -math::inf));
    d = d_prev * f1 + other_d * f2;
#pragma unroll
    for (size_t i = 0; i < vec_size; ++i) {
      o[i] = o[i] * f1 + other_o[i] * f2;
    }
  }

  /*!
   * \brief Merge the state with another state.
   * \param other The other state.
   */
  __device__ __forceinline__ void merge(const state_t<vec_size>& other) {
    merge(other.o, other.m, other.d);
  }

  __device__ __forceinline__ void normalize() {
    // only normalize by d when not normalized on the fly; empty states
    // (d == 0) keep zero output instead of 0/0 = NaN
    float d_rcp = (d > 0.f) ? __fdividef(1.f, d) : 0.f;
#pragma unroll
    for (size_t i = 0; i < vec_size; ++i) {
      o[i] = o[i] * d_rcp;
    }
  }
};

// ============================== layout.cuh / page.cuh ==============================

enum class QKVLayout {
  // [seq_len, num_heads, head_dim]
  kNHD = 0U,
  // [num_heads, seq_len, head_dim]
  kHND = 1U,
};

/*!
 * \brief Paged key-value cache
 * \tparam DType The data type of the key-value cache
 * \tparam IdType The index data type of the kv-cache
 */
template <typename DType, typename IdType>
struct paged_kv_t {
  uint_fastdiv page_size;
  uint32_t num_heads;
  uint32_t head_dim;
  uint32_t batch_size;
  uint32_t stride_page;
  uint32_t stride_n;
  uint32_t stride_h;

  // Internal layout:
  // [max_num_pages, num_heads, page_size, head_dim] if layout == HND
  // [max_num_pages, page_size, num_heads, head_dim] if layout == NHD
  DType* k_data;
  DType* v_data;
  // [GLUE] The driver's dense block_table [batch_size][max_pages_per_seq] (-1 past a sequence's last
  // page) is used directly as the page index array (upstream: compact CSR array of page ids).
  IdType* indices;
  // [batch_size + 1] The page indptr array.
  // [GLUE] Unused (nullptr) for the dense driver table: the row stride is params.max_pages_per_seq.
  IdType* indptr;
  // [GLUE] [batch_size] The driver's seq_lens (upstream: last_page_len, the fill of the last page).
  IdType* kv_len;

  __host__ __device__ __forceinline__ paged_kv_t()
      : page_size(),
        num_heads(0),
        head_dim(0),
        batch_size(0),
        stride_page(0),
        stride_n(0),
        stride_h(0),
        k_data(nullptr),
        v_data(nullptr),
        indices(nullptr),
        indptr(nullptr),
        kv_len(nullptr) {}

  __host__ __forceinline__ paged_kv_t(uint32_t num_heads, uint32_t page_size, uint32_t head_dim,
                                      uint32_t batch_size, QKVLayout layout, DType* k_data,
                                      DType* v_data, IdType* indices, IdType* indptr,
                                      IdType* kv_len)
      : page_size(page_size),
        num_heads(num_heads),
        head_dim(head_dim),
        batch_size(batch_size),
        k_data(k_data),
        v_data(v_data),
        indices(indices),
        indptr(indptr),
        kv_len(kv_len) {
    stride_page = num_heads * page_size * head_dim;
    stride_n = layout == QKVLayout::kHND ? head_dim : num_heads * head_dim;
    stride_h = layout == QKVLayout::kHND ? page_size * head_dim : head_dim;
  }

  // [GLUE] upstream: (indptr[b + 1] - indptr[b] - 1) * page_size + last_page_len[b]
  __host__ __device__ __forceinline__ uint32_t get_length(uint32_t batch_idx) const {
    return kv_len[batch_idx];
  }

  /*!
   * \brief Compute the offset of element in the allocated buffer.
   * \param page_idx The page index
   * \param head_idx The head index
   * \param entry_idx The page entry index
   * \param feat_idx The feature index
   */
  __host__ __device__ __forceinline__ size_t get_elem_offset(size_t page_idx, size_t head_idx,
                                                             size_t entry_idx,
                                                             size_t feat_idx) const {
    return page_idx * stride_page + head_idx * stride_h + entry_idx * stride_n + feat_idx;
  }

  __device__ __forceinline__ size_t protective_get_kv_offset(IdType page_iter, uint32_t head_idx,
                                                             uint32_t entry_idx, uint32_t feat_idx,
                                                             IdType last_indptr) const {
    if (page_iter < last_indptr) {
      // [GLUE] max(., 0): the dense table holds -1 past a sequence's last page. Those offsets are
      // only used by predicated-off loads; page 0 keeps the address inside the cache.
      return get_elem_offset(max(__ldg(indices + page_iter), 0), head_idx, entry_idx, feat_idx);
    } else {
      return 0;
    }
  }
};

// ============================== default_decode_params.cuh ==============================

template <typename DTypeQ_, typename DTypeKV_, typename DTypeO_, typename IdType_>
struct BatchDecodeParams {
  using DTypeQ = DTypeQ_;
  using DTypeKV = DTypeKV_;
  using DTypeO = DTypeO_;
  using IdType = IdType_;

  DTypeQ* q;
  paged_kv_t<DTypeKV, IdType> paged_kv;
  DTypeO* o;
  float* lse;
  uint32_t padded_batch_size;
  uint32_t num_qo_heads;
  IdType q_stride_n;
  IdType q_stride_h;
  float sm_scale;

  IdType* request_indices;    // [padded_batch_size] sequence of each work item
  IdType* kv_tile_indices;    // [padded_batch_size] chunk index of each work item inside its sequence
  IdType* o_indptr;           // [batch_size + 1] (unused: the per-block plan derives the offsets)
  IdType* kv_chunk_size_ptr;  // [1] tokens per chunk
  bool partition_kv;
  // [GLUE] Per-block device plan: one work item per KV chunk, grid = (max_chunks, num_kv_heads).
  // (No chunk table in global memory any more: every block recomputes it in shared memory.)
  uint32_t max_chunks;          // == gridDim.x
  uint32_t max_pages_per_seq;   // dense block-table row stride

  __device__ __host__ BatchDecodeParams()
      : q(nullptr),
        paged_kv(),
        o(nullptr),
        lse(nullptr),
        padded_batch_size(0),
        num_qo_heads(0),
        q_stride_n(0),
        q_stride_h(0),
        sm_scale(0.0f),
        request_indices(nullptr),
        kv_tile_indices(nullptr),
        o_indptr(nullptr),
        kv_chunk_size_ptr(nullptr),
        partition_kv(false),
        max_chunks(0),
        max_pages_per_seq(0) {}

  __host__ __device__ __forceinline__ int32_t get_qo_len(int32_t batch_idx) const { return 1; }

  __host__ __device__ __forceinline__ int32_t get_kv_len(int32_t batch_idx) const {
    return paged_kv.get_length(batch_idx);
  }
};

// ============================== variants.cuh / variant_helper.cuh ==============================

// DefaultAttention<use_custom_mask=false, use_sliding_window=false, use_logits_soft_cap=false,
// use_alibi=false> with the AttentionVariantBase hooks it inherits written out.
struct DefaultAttention {
  static constexpr bool use_softmax = true;

  uint32_t qo_len, kv_len;
  float sm_scale_log2;

  // Create closure
  template <typename Params>
  __device__ __host__ DefaultAttention(const Params& params, uint32_t batch_idx,
                                       uint8_t* smem_ptr) {
    qo_len = params.get_qo_len(batch_idx);
    kv_len = params.get_kv_len(batch_idx);
    sm_scale_log2 = params.sm_scale * math::log2e;
  }

  template <typename Params, typename T>
  __device__ __forceinline__ T LogitsTransform(const Params& params, T logits, uint32_t batch_idx,
                                               uint32_t qo_idx, uint32_t kv_idx,
                                               uint32_t qo_head_idx, uint32_t kv_head_idx) {
    return logits;
  }

  template <typename Params>
  __device__ __forceinline__ bool LogitsMask(const Params& params, uint32_t batch_idx,
                                             uint32_t qo_idx, uint32_t kv_idx,
                                             uint32_t qo_head_idx, uint32_t kv_head_idx) {
    return true;
  }

  template <typename Params, typename T, typename T_M>
  __device__ __forceinline__ T OutputTransform(const Params& params, T output, uint32_t batch_idx,
                                               uint32_t qo_idx, uint32_t qo_head_idx, T_M& m,
                                               float& d, float scale) {
    float d_rcp = (m != -math::inf) ? math::ptx_rcp(d) : 0.f;
    return output * d_rcp;
  }
};

// ============================== [GLUE] per-block decode plan ==============================

// [GLUE] Round 3 ran a separate paged_attention_plan_kernel (a single block on a single SM) that
// wrote the chunk table and the chunk prefix sum to global memory, and the main and the merge kernel
// read them back. Every block now recomputes the same plan locally: one launch less, no int scratch
// buffer and no global read-after-write (which was a race in an earlier round). The helpers below
// are warp-synchronous (no shared memory, no barrier), so every warp of a block computes the same
// integers and the two kernels agree bit for bit.
constexpr uint32_t kPA_PLAN_FLOOR_C = constexpr_max(128U / (uint32_t)PA_PAGE_SIZE, 1U);

// pages (of PA_PAGE_SIZE tokens) of one sequence, at least 1
__device__ __forceinline__ uint32_t plan_pages(const int32_t* __restrict__ seq_lens, uint32_t b) {
  return constexpr_max(ceil_div((uint32_t)__ldg(seq_lens + b), (uint32_t)PA_PAGE_SIZE), 1U);
}

// number of chunks when a sequence's pages are split into groups of `c` pages (all lanes of the warp
// return the same value)
__device__ __forceinline__ uint32_t plan_count_chunks(const int32_t* __restrict__ seq_lens,
                                                     uint32_t batch, uint32_t c, uint32_t tid) {
  uint32_t v = 0;
  for (uint32_t b = (tid & 31u); b < batch; b += 32u) {
    v += ceil_div(plan_pages(seq_lens, b), c);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

// smallest chunk size (in pages) whose balanced split of every sequence needs <= max_chunks chunks
// (round 3's plan-kernel binary search, integer-only, hence identical in every warp and block)
__device__ __forceinline__ uint32_t plan_chunk_size(const int32_t* __restrict__ seq_lens,
                                                    uint32_t batch, uint32_t max_chunks,
                                                    uint32_t max_pages_per_seq, uint32_t tid) {
  uint32_t low = kPA_PLAN_FLOOR_C;
  uint32_t high = constexpr_max(max_pages_per_seq, kPA_PLAN_FLOOR_C);
  while (low < high) {
    const uint32_t mid = (low + high) >> 1;
    if (plan_count_chunks(seq_lens, batch, mid, tid) > max_chunks) {
      low = mid + 1;
    } else {
      high = mid;
    }
  }
  if (plan_count_chunks(seq_lens, batch, low, tid) > max_chunks) {
    low = constexpr_max(max_pages_per_seq, kPA_PLAN_FLOOR_C);
  }
  return low;
}

// ============================== cascade.cuh (merge partial states) ==============================

template <uint32_t bdx, uint32_t bdy, uint32_t vec_size, typename DTypeIn>
__device__ __forceinline__ void threadblock_sync_state(state_t<vec_size>& st, DTypeIn* v_smem,
                                                       float* s_smem,
                                                       const uint32_t tx = threadIdx.x,
                                                       const uint32_t ty = threadIdx.y) {
  constexpr uint32_t head_dim = vec_size * bdx;
  st.o.cast_store(v_smem + ty * head_dim + tx * vec_size);
  if (tx == 0) {
    s_smem[ty] = st.get_lse();
  }
  st.init();
  __syncthreads();

#pragma unroll
  for (uint32_t iter = 0; iter < bdy; ++iter) {
    float s = s_smem[iter];
    vec_t<float, vec_size> v;
    v.cast_load(v_smem + iter * head_dim + tx * vec_size);
    st.merge(v, s, 1);
  }
}

// [GLUE] One work item = (chunk, kv head), so the partials of a (sequence, head) are
// S[base + item * num_kv_heads * num_heads + head_idx] and V[(base + item * num_kv_heads) *
// num_heads * head_dim + head_idx * head_dim + ...], where item = s_base[pos] + offset.
// The chunk table comes from the same per-block plan helper the main kernel uses (round 3 read it
// from global memory, written by a separate plan kernel).
template <uint32_t vec_size, uint32_t bdx, uint32_t bdy, uint32_t num_smem_stages, typename DTypeIn,
          typename DTypeO, typename IdType>
__global__ void PersistentVariableLengthMergeStatesKernel(
    DTypeIn* __restrict__ V, float* __restrict__ S, DTypeO* __restrict__ v_merged,
    float* __restrict__ s_merged, uint32_t num_heads, uint32_t num_kv_heads, uint32_t batch_size,
    const int32_t* __restrict__ seq_lens, uint32_t max_chunks, uint32_t max_pages_per_seq,
    uint32_t max_seq_len, uint32_t* __restrict__ seq_len_ptr) {
  uint32_t tx = threadIdx.x, ty = threadIdx.y;
  constexpr uint32_t num_threads = bdx * bdy;
  const uint32_t tid = ty * bdx + tx;
  uint32_t cta_id = blockIdx.x;
  uint32_t num_ctas = gridDim.x;
  const uint32_t seq_len = seq_len_ptr ? *seq_len_ptr : max_seq_len;
  constexpr uint32_t vec_bits = sizeof(DTypeIn) * vec_size * 8;
  constexpr uint32_t head_dim = vec_size * bdx;
  extern __shared__ uint8_t smem[];
  DTypeIn* v_smem = (DTypeIn*)smem;
  float* s_smem = (float*)(smem + num_smem_stages * bdy * head_dim * sizeof(DTypeIn));
  uint32_t* s_base =
      (uint32_t*)(smem + num_smem_stages * bdy * head_dim * sizeof(DTypeIn) +
                  num_threads * sizeof(float));  // [batch_size + 1] first work item of a sequence

  // per-block plan: same chunk size C and same per-sequence base offsets as the main kernel (one
  // warp computes it, the rest of the block waits at the barrier)
  if (tid < 32) {
    const uint32_t c = plan_chunk_size(seq_lens, batch_size, max_chunks, max_pages_per_seq, tid);
    if (tid == 0) {
      uint32_t base = 0;
      for (uint32_t b = 0; b < batch_size; ++b) {
        const uint32_t len_b = (uint32_t)seq_lens[b];
        const uint32_t pages_b = constexpr_max(ceil_div(len_b, (uint32_t)PA_PAGE_SIZE), 1U);
        s_base[b] = min(base, max_chunks);  // round 3 clamped o_indptr the same way
        base += ceil_div(pages_b, c);
      }
      s_base[batch_size] = min(base, max_chunks);
    }
  }
  __syncthreads();

  // One work item = (chunk, kv head), so a (sequence, head) item stride is num_kv_heads *
  // num_qo_heads in tmp_s and num_qo_heads * head_dim in tmp_v; the kv head of a query head is
  // head_idx / group with group = num_qo_heads / num_kv_heads.
  const uint32_t num_kv = num_kv_heads;
  const uint32_t group = num_heads / num_kv;
  const uint32_t s_item_stride = num_kv * num_heads;
  const uint32_t v_item_stride = num_heads * head_dim;

#pragma unroll 1
  for (uint32_t i = cta_id; i < seq_len * num_heads; i += num_ctas) {
    // NOTE (Yilong): necessary to prevent hazard on smaller `num_index_sets`
    __syncthreads();

    uint32_t pos = i / num_heads;
    uint32_t head_idx = i % num_heads;
    state_t<vec_size> st;
    const uint32_t num_index_sets = s_base[pos + 1] - s_base[pos];
    const uint32_t sbase = s_base[pos] * s_item_stride + (head_idx / group) * num_heads + head_idx;
    const uint32_t vbase = (s_base[pos] * num_heads + head_idx) * head_dim;

    if (num_index_sets == 0) {
      vec_t<DTypeO, vec_size> v;
      v.fill(DTypeO(0.f));
      v.store(v_merged + (pos * num_heads + head_idx) * head_dim + tx * vec_size);
      if (tx == 0 && ty == 0 && s_merged != nullptr) {
        s_merged[pos * num_heads + head_idx] = -math::inf;
      }
      continue;
    }

    if (num_index_sets == 1) {
      vec_t<DTypeO, vec_size> v;
      v.cast_load(V + vbase + tx * vec_size);
      v.store(v_merged + (pos * num_heads + head_idx) * head_dim + tx * vec_size);
      if (tx == 0 && ty == 0 && s_merged != nullptr) {
        s_merged[pos * num_heads + head_idx] = S[sbase];
      }
      continue;
    }

#pragma unroll
    for (uint32_t iter = 0; iter < num_smem_stages; ++iter) {
      cp_async::pred_load<vec_bits, PrefetchMode::kPrefetch, SharedMemFillMode::kNoFill>(
          v_smem + (iter * bdy + ty) * head_dim + tx * vec_size,
          V + vbase + (iter * bdy + ty) * v_item_stride + tx * vec_size,
          (iter * bdy + ty) < num_index_sets);
      cp_async::commit_group();
    }
#pragma unroll 4
    for (uint32_t iter = 0; iter < ceil_div(num_index_sets, bdy); ++iter) {
      if (iter % bdx == 0) {
        s_smem[ty * bdx + tx] =
            iter * bdy + (ty * bdx + tx) < num_index_sets
                ? S[sbase + (iter * bdy + ty * bdx + tx) * s_item_stride]
                : 0.f;
        __syncthreads();
      }
      cp_async::wait_group<num_smem_stages - 1>();
      __syncthreads();
      vec_t<float, vec_size> v;
      v.cast_load(v_smem + ((iter % num_smem_stages) * bdy + ty) * head_dim + tx * vec_size);
      if (iter * bdy + ty < num_index_sets) {
        float s = s_smem[(iter % bdx) * bdy + ty];
        st.merge(v, s, 1);
      }
      __syncthreads();
      cp_async::pred_load<vec_bits, PrefetchMode::kPrefetch, SharedMemFillMode::kNoFill>(
          v_smem + ((iter % num_smem_stages) * bdy + ty) * head_dim + tx * vec_size,
          V + vbase + ((iter + num_smem_stages) * bdy + ty) * v_item_stride + tx * vec_size,
          (iter + num_smem_stages) * bdy + ty < num_index_sets);
      cp_async::commit_group();
    }
    cp_async::wait_group<0>();
    __syncthreads();

    st.normalize();
    threadblock_sync_state<bdx, bdy, vec_size>(st, v_smem, s_smem);
    st.normalize();

    st.o.cast_store(v_merged + (pos * num_heads + head_idx) * head_dim + tx * vec_size);
    if (tx == 0 && ty == 0 && s_merged != nullptr) {
      s_merged[pos * num_heads + head_idx] = st.get_lse();
    }
  }
}

// [GLUE] Launch of the merge kernel: no occupancy query (a fixed one-wave grid is enough here and
// the query is host overhead on the timed path); the kernel's grid-stride loop covers any size.
template <typename DTypeIn, typename DTypeO, typename IdType>
cudaError_t VariableLengthMergeStates(DTypeIn* v, float* s, DTypeO* v_merged, float* s_merged,
                                      uint32_t num_heads, uint32_t head_dim, uint32_t num_kv_heads,
                                      uint32_t batch_size, const int32_t* seq_lens,
                                      uint32_t max_chunks, uint32_t max_pages_per_seq,
                                      uint32_t max_seq_len, uint32_t* seq_len,
                                      cudaStream_t stream = nullptr) {
  constexpr uint32_t HEAD_DIM = PA_HEAD_DIM;
  constexpr uint32_t vec_size = std::max<size_t>(16U / sizeof(DTypeIn), HEAD_DIM / 32U);
  constexpr uint32_t bdx = HEAD_DIM / vec_size;
  constexpr uint32_t num_threads = 128;
  constexpr uint32_t bdy = num_threads / bdx;
  constexpr uint32_t num_smem_stages = 4;
  const uint32_t smem_size = num_smem_stages * bdy * head_dim * sizeof(DTypeIn) +
                             num_threads * sizeof(float) + (batch_size + 1) * sizeof(uint32_t);
  auto kernel = PersistentVariableLengthMergeStatesKernel<vec_size, bdx, bdy, num_smem_stages,
                                                          DTypeIn, DTypeO, IdType>;
  // one block per (sequence, head) item, capped
  const uint32_t work = max_seq_len * num_heads;
  const uint32_t nblks = std::min<uint32_t>(kPA_MAX_MERGE_BLOCKS, std::max<uint32_t>(work, 1U));
  // the attribute call is host overhead on the timed path: only do it when the size grows
  static uint32_t attr_size = 0;
  if (smem_size > attr_size) {
    FLASHINFER_CUDA_CALL(
        cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
    attr_size = smem_size;
  }
  kernel<<<dim3(nblks), dim3(bdx, bdy), smem_size, stream>>>(v, s, v_merged, s_merged, num_heads,
                                                             num_kv_heads, batch_size, seq_lens,
                                                             max_chunks, max_pages_per_seq,
                                                             max_seq_len, seq_len);
  return cudaSuccess;
}

// ============================== decode.cuh (device code) ==============================

template <uint32_t vec_size, uint32_t bdx, uint32_t tile_size,
          typename AttentionVariant, typename Params, typename T>
__device__ __forceinline__ void compute_qk(
    const Params& params, AttentionVariant variant, const uint32_t batch_idx, const T* smem,
    const vec_t<float, vec_size>& q_vec, uint32_t kv_idx_base,
    uint32_t iter_base, uint32_t iter_bound, uint32_t qo_head_idx, uint32_t kv_head_idx, float* s,
    state_t<vec_size>& st, const uint32_t tx, const uint32_t ty, const uint32_t tz) {
  float m_prev = st.m;
#pragma unroll
  for (uint32_t j = 0; j < tile_size; ++j) {
    vec_t<float, vec_size> k_vec;
    k_vec.cast_load(smem + (j * bdx + tx) * vec_size);
    s[j] = 0.f;
#pragma unroll
    for (uint32_t i = 0; i < vec_size; ++i) {
      s[j] += q_vec[i] * k_vec[i];
    }
#pragma unroll
    for (uint32_t offset = bdx / 2; offset > 0; offset /= 2) {
      s[j] += math::shfl_xor_sync(s[j], offset);
    }
    const uint32_t pos = kv_idx_base + tz * tile_size + j;
    s[j] = variant.LogitsTransform(params, s[j], batch_idx, /*qo_idx=*/0, /*kv_idx=*/pos,
                                   qo_head_idx, kv_head_idx);
    if constexpr (variant.use_softmax) {
      s[j] *= variant.sm_scale_log2;
    }

    bool mask = variant.LogitsMask(params, batch_idx, /*qo_idx=*/0, /*kv_idx=*/pos, qo_head_idx,
                                   kv_head_idx);
    s[j] = (iter_base + tz * tile_size + j < iter_bound && mask) ? s[j] : -math::inf;
    st.m = max(st.m, s[j]);
  }

  if constexpr (variant.use_softmax) {
    // Per-row clamp: fully masked tiles (st.m == -inf) yield exp2(-inf) = 0, not NaN.
    const float m_scaled = max(st.m, -cuda::std::numeric_limits<float>::max());
    float o_scale = math::ptx_exp2(m_prev - m_scaled);
    st.d *= o_scale;
#pragma unroll
    for (uint32_t j = 0; j < tile_size; ++j) {
      s[j] = math::ptx_exp2(s[j] - m_scaled);
      st.d += s[j];
    }
#pragma unroll
    for (uint32_t i = 0; i < vec_size; ++i) {
      st.o[i] = st.o[i] * o_scale;
    }
  }
}

template <uint32_t vec_size, uint32_t bdx, uint32_t tile_size, typename T>
__device__ __forceinline__ void update_local_state(const T* smem, const float* s,
                                                   uint32_t compute_stage_idx,
                                                   state_t<vec_size>& st, uint32_t tx) {
#pragma unroll
  for (uint32_t j = 0; j < tile_size; ++j) {
    vec_t<float, vec_size> v_vec;
    v_vec.cast_load(smem + (j * bdx + tx) * vec_size);
#pragma unroll
    for (uint32_t i = 0; i < vec_size; ++i) {
      st.o[i] = st.o[i] + s[j] * v_vec[i];
    }
  }
}

template <uint32_t vec_size, uint32_t bdx, uint32_t bdy, uint32_t bdz, typename AttentionVariant>
__device__ __forceinline__ void sync_state(AttentionVariant variant, state_t<vec_size>& st,
                                           float* smem, float* smem_md, const uint32_t tx,
                                           const uint32_t ty, const uint32_t tz) {
  if constexpr (bdz > 1) {
    constexpr uint32_t head_dim = bdx * vec_size;
    auto block = cg::this_thread_block();
    st.o.store(smem + (tz * bdy + ty) * head_dim + tx * vec_size);
    if constexpr (variant.use_softmax) {
      if (tx == 0) {
        smem_md[(tz * bdy + ty) * 2] = st.m;
        smem_md[(tz * bdy + ty) * 2 + 1] = st.d;
      }
      block.sync();
      st.init();
#pragma unroll
      for (uint32_t j = 0; j < bdz; ++j) {
        float mz = smem_md[(j * bdy + ty) * 2], dz = smem_md[(j * bdy + ty) * 2 + 1];
        vec_t<float, vec_size> oz;
        oz.load(smem + (j * bdy + ty) * head_dim + tx * vec_size);
        st.merge(oz, mz, dz);
      }
    } else {
      block.sync();
      st.init();
#pragma unroll
      for (uint32_t j = 0; j < bdz; ++j) {
        vec_t<float, vec_size> oz;
        oz.load(smem + (j * bdy + ty) * head_dim + tx * vec_size);
#pragma unroll
        for (uint32_t i = 0; i < vec_size; ++i) {
          st.o[i] += oz[i];
        }
      }
    }
  }
}

template <uint32_t num_stages_smem, uint32_t tile_size_per_bdx,
          uint32_t vec_size, uint32_t bdx, uint32_t bdy, uint32_t bdz, typename AttentionVariant,
          typename Params>
__device__ __inline__ void BatchDecodeWithPagedKVCacheDevice(const Params& params, uint8_t smem[],
                                                             const uint32_t bx = blockIdx.x,
                                                             const uint32_t by = blockIdx.y,
                                                             const uint32_t tx = threadIdx.x,
                                                             const uint32_t ty = threadIdx.y,
                                                             const uint32_t tz = threadIdx.z) {
  auto block = cg::this_thread_block();
  using DTypeQ = typename Params::DTypeQ;
  using DTypeKV = typename Params::DTypeKV;
  using DTypeO = typename Params::DTypeO;
  using IdType = typename Params::IdType;
  const DTypeQ* q = params.q;
  DTypeO* o = params.o;
  float* lse = params.lse;
  const auto paged_kv = params.paged_kv;
  const uint32_t num_qo_heads = params.num_qo_heads;

  constexpr uint32_t head_dim = bdx * vec_size;
  // [GLUE] Static one-wave grid (max_chunks, num_kv_heads). The decode plan is recomputed here by
  // the same warp-synchronous helpers the merge kernel calls (round 3 read it from global memory
  // written by a separate one-block plan kernel): one launch less and no global plan state. Only the
  // 4 scalars of this block's own chunk are published, through 16 B of shared memory.
  constexpr uint32_t num_threads = bdx * bdy * bdz;
  constexpr uint32_t smem_kv_region =
      constexpr_max(2 * num_stages_smem * tile_size_per_bdx * bdy * bdz * head_dim * sizeof(DTypeKV),
                    bdz * bdy * head_dim * sizeof(float));
  constexpr uint32_t smem_md_bytes =
      constexpr_max(tile_size_per_bdx * num_threads * sizeof(DTypeKV*),
                    2 * bdy * bdz * sizeof(float));
  const uint32_t tid = (tz * bdy + ty) * bdx + tx;
  const int32_t* __restrict__ seq_lens =
      reinterpret_cast<const int32_t*>(params.paged_kv.kv_len);
  const uint32_t batch_size = params.padded_batch_size;
  const uint32_t max_chunks = params.max_chunks;
  uint32_t* s_chunk = (uint32_t*)(smem + smem_kv_region + smem_md_bytes);  // [4]: batch_idx,
                                                                          // chunk_start, chunk_size,
                                                                          // n_chunks
  if (tid < 32) {  // one warp runs the whole plan; the rest of the block waits at the barrier
    const uint32_t pages_per_chunk = plan_chunk_size(seq_lens, batch_size, max_chunks,
                                                     params.max_pages_per_seq, tid);
    if (tid == 0) {
      s_chunk[0] = 0, s_chunk[1] = 0, s_chunk[2] = 0;
      uint32_t base = 0;
      for (uint32_t b = 0; b < batch_size; ++b) {
        const uint32_t len_b = (uint32_t)seq_lens[b];
        const uint32_t pages_b = constexpr_max(ceil_div(len_b, (uint32_t)PA_PAGE_SIZE), 1U);
        const uint32_t n_b = ceil_div(pages_b, pages_per_chunk);
        if (bx >= base && bx < base + n_b) {
          // balanced split of pages_b pages into n_b chunks (round 3's plan-kernel formula)
          const uint32_t sp = (bx - base) * pages_b / n_b;
          const uint32_t ep = (bx - base + 1) * pages_b / n_b;
          s_chunk[0] = b;
          s_chunk[1] = sp * (uint32_t)PA_PAGE_SIZE;
          s_chunk[2] = min(ep * (uint32_t)PA_PAGE_SIZE, len_b) - s_chunk[1];
        }
        base += n_b;
      }
      s_chunk[3] = min(base, max_chunks);
    }
  }
  __syncthreads();
  if (bx >= s_chunk[3]) return;  // uniform exit, after the plan is published
  const uint32_t batch_idx = s_chunk[0];
  const uint32_t kv_head_idx = by;
  const uint32_t qo_head_idx = kv_head_idx * bdy + ty;
  const uint32_t chunk_start = s_chunk[1];
  const uint32_t chunk_size = s_chunk[2];

  AttentionVariant variant(params, batch_idx, smem);
  DTypeKV* k_smem = (DTypeKV*)smem;
  DTypeKV* v_smem = (DTypeKV*)(smem + num_stages_smem * tile_size_per_bdx * bdy * bdz * head_dim *
                                          sizeof(DTypeKV));
  // sync_state (bdz > 1) reuses the K+V buffer as float storage for st.o; smem_kv_region (declared
  // with the plan above) reserves max(K+V data, st.o float) so kv_offset_smem/smem_md do not
  // overlap st.o (see single decode).
  size_t* kv_offset_smem = (size_t*)(smem + smem_kv_region);
  float* smem_md = (float*)(smem + smem_kv_region);

  vec_t<float, vec_size> q_vec;
  const uint32_t q_stride_n = params.q_stride_n;
  const uint32_t q_stride_h = params.q_stride_h;
  q_vec.cast_load(q + batch_idx * q_stride_n + qo_head_idx * q_stride_h + tx * vec_size);

  // preload k/v tiles
  uint32_t stage_idx = 0;
  constexpr uint32_t vec_bits = sizeof(DTypeKV) * vec_size * 8;
  // [GLUE] dense block table: indptr[b] = b * max_pages_per_seq (no indptr array any more)
  const IdType last_indptr = (IdType)(paged_kv.batch_size * params.max_pages_per_seq);

  static_assert(num_stages_smem <= bdx);
  uint32_t packed_page_iter_base = batch_idx * params.max_pages_per_seq * paged_kv.page_size +
                                   chunk_start;
#pragma unroll
  for (uint32_t j = 0; j < tile_size_per_bdx; ++j) {
    uint32_t q, r;
    paged_kv.page_size.divmod(packed_page_iter_base + ((j * bdz + tz) * bdy + ty) * bdx + tx, q, r);
    kv_offset_smem[((j * bdz + tz) * bdy + ty) * bdx + tx] =
        paged_kv.protective_get_kv_offset(q, kv_head_idx, r, 0, last_indptr);
  }
  block.sync();

  size_t kv_offset[tile_size_per_bdx];
#pragma unroll
  for (uint32_t iter = 0; iter < num_stages_smem; ++iter) {
#pragma unroll
    for (uint32_t j = 0; j < tile_size_per_bdx; ++j) {
      kv_offset[j] =
          kv_offset_smem[((iter * bdz + tz) * bdy + ty) * tile_size_per_bdx + j] + tx * vec_size;
    }
#pragma unroll
    for (uint32_t j = 0; j < tile_size_per_bdx; ++j) {
      cp_async::pred_load<vec_bits, PrefetchMode::kPrefetch, SharedMemFillMode::kNoFill>(
          k_smem + (((stage_idx * bdz + tz) * bdy + ty) * tile_size_per_bdx + j) * head_dim +
              tx * vec_size,
          paged_kv.k_data + kv_offset[j],
          ((iter * bdz + tz) * bdy + ty) * tile_size_per_bdx + j < chunk_size);
    }
    cp_async::commit_group();
#pragma unroll
    for (uint32_t j = 0; j < tile_size_per_bdx; ++j) {
      cp_async::pred_load<vec_bits, PrefetchMode::kPrefetch, SharedMemFillMode::kFillZero>(
          v_smem + (((stage_idx * bdz + tz) * bdy + ty) * tile_size_per_bdx + j) * head_dim +
              tx * vec_size,
          paged_kv.v_data + kv_offset[j],
          ((iter * bdz + tz) * bdy + ty) * tile_size_per_bdx + j < chunk_size);
    }
    cp_async::commit_group();
    stage_idx = (stage_idx + 1) % num_stages_smem;
  }

  state_t<vec_size> st;
  float s[bdy * tile_size_per_bdx];

#pragma unroll 2
  for (uint32_t iter = 0; iter < ceil_div(chunk_size, tile_size_per_bdx * bdy * bdz); ++iter) {
    if ((iter + num_stages_smem) % bdx == 0) {
#pragma unroll
      for (uint32_t j = 0; j < tile_size_per_bdx; ++j) {
        uint32_t q, r;
        paged_kv.page_size.divmod(
            packed_page_iter_base + ((iter + num_stages_smem) * tile_size_per_bdx * bdy * bdz +
                                     ((j * bdz + tz) * bdy + ty) * bdx + tx),
            q, r);
        kv_offset_smem[((j * bdz + tz) * bdy + ty) * bdx + tx] =
            paged_kv.protective_get_kv_offset(q, kv_head_idx, r, 0, last_indptr);
      }
    }
    // compute qk
    cp_async::wait_group<2 * num_stages_smem - 1>();
    block.sync();
    compute_qk<vec_size, bdx, bdy * tile_size_per_bdx>(
        params, variant, batch_idx,
        k_smem + (stage_idx * bdz + tz) * bdy * tile_size_per_bdx * head_dim, q_vec,
        chunk_start + iter * tile_size_per_bdx * bdy * bdz,
        iter * tile_size_per_bdx * bdy * bdz, chunk_size, qo_head_idx, kv_head_idx, s, st, tx, ty,
        tz);
    block.sync();

#pragma unroll
    for (uint32_t j = 0; j < tile_size_per_bdx; ++j) {
      kv_offset[j] = kv_offset_smem[((((iter + num_stages_smem) % bdx) * bdz + tz) * bdy + ty) *
                                        tile_size_per_bdx +
                                    j] +
                     tx * vec_size;
    }

    // load k tiles
#pragma unroll
    for (uint32_t j = 0; j < tile_size_per_bdx; ++j) {
      cp_async::pred_load<vec_bits, PrefetchMode::kPrefetch, SharedMemFillMode::kNoFill>(
          k_smem + (((stage_idx * bdz + tz) * bdy + ty) * tile_size_per_bdx + j) * head_dim +
              tx * vec_size,
          paged_kv.k_data + kv_offset[j],
          (((iter + num_stages_smem) * bdz + tz) * bdy + ty) * tile_size_per_bdx + j < chunk_size);
    }
    cp_async::commit_group();

    // update m/d/o states
    cp_async::wait_group<2 * num_stages_smem - 1>();
    block.sync();
    update_local_state<vec_size, bdx, bdy * tile_size_per_bdx>(
        v_smem + (stage_idx * bdz + tz) * bdy * tile_size_per_bdx * head_dim, s, stage_idx, st, tx);
    block.sync();

    // load v tiles
#pragma unroll
    for (uint32_t j = 0; j < tile_size_per_bdx; ++j) {
      cp_async::pred_load<vec_bits, PrefetchMode::kPrefetch, SharedMemFillMode::kFillZero>(
          v_smem + (((stage_idx * bdz + tz) * bdy + ty) * tile_size_per_bdx + j) * head_dim +
              tx * vec_size,
          paged_kv.v_data + kv_offset[j],
          (((iter + num_stages_smem) * bdz + tz) * bdy + ty) * tile_size_per_bdx + j < chunk_size);
    }
    cp_async::commit_group();
    stage_idx = (stage_idx + 1) % num_stages_smem;
  }
  cp_async::wait_group<0>();
  block.sync();

  // sync local state of all warps inside a threadblock
  sync_state<vec_size, bdx, bdy, bdz>(variant, st, reinterpret_cast<float*>(smem), smem_md, tx, ty,
                                      tz);
#pragma unroll
  for (size_t i = 0; i < vec_size; ++i) {
    st.o[i] = variant.OutputTransform(params, st.o[i], bx, /*qo_idx=*/0, qo_head_idx, st.m, st.d,
                                      /*scale=*/1.0f);
  }

  // [GLUE] Partial state of work item bx = chunk * num_kv_heads + kv_head_idx (no partition_kv
  // branch: every launched chunk writes its own partial).
  if (tz == 0) {
    // tmp_v is [item][GROUP_SIZE][head_dim] (the group-local head ty is the row) and tmp_s is
    // [item][num_qo_heads]; the merge kernel's num_qo_heads * head_dim per-chunk stride equals
    // num_kv_heads * GROUP_SIZE * head_dim.
    const uint32_t item = bx * gridDim.y + kv_head_idx;  // gridDim.y == num_kv_heads
    st.o.cast_store(o + (item * bdy + ty) * head_dim + tx * vec_size);
    if (lse != nullptr) {
      lse[item * num_qo_heads + qo_head_idx] = st.get_lse();
    }
  }
}

// The main kernel (upstream name: BatchDecodeWithPagedKVCacheKernel). Two launches per call: this one
// and the merge kernel; the plan kernel of round 3 is gone.
// [GLUE] __launch_bounds__(threads, min blocks/SM) pins the register budget (<= 64 registers for the
// 128-thread block of GROUP_SIZE <= 8) so the host's one-exact-wave grid really is one resident wave
// on every SM: 8 blocks/SM x 142 SMs = 1136 blocks. The wider block of GROUP_SIZE == 16 gets a
// looser bound (it can only fit 6 blocks/SM anyway, 1536 threads/SM).
template <uint32_t num_stages_smem, uint32_t tile_size_per_bdx, uint32_t vec_size, uint32_t bdx,
          uint32_t bdy, uint32_t bdz, typename AttentionVariant, typename Params>
__global__ void __launch_bounds__(bdx * bdy * bdz, pa_wave_blocks_per_sm(bdx * bdy * bdz))
    paged_attention_kernel(const __grid_constant__ Params params) {
  extern __shared__ uint8_t smem[];
  BatchDecodeWithPagedKVCacheDevice<num_stages_smem, tile_size_per_bdx, vec_size, bdx, bdy, bdz,
                                    AttentionVariant>(params, smem);
}

// ============================== scheduler.cuh (kernel config) ==============================

// Thread-block shape and shared-memory size of the decode kernel. Upstream repeats these lines in
// the work estimation and in the dispatch function; NUM_STAGES_SMEM is 2 for compute capability >= 8.
template <uint32_t GROUP_SIZE, uint32_t HEAD_DIM, typename AttentionVariant, typename Params>
struct BatchDecodeKernelConfig {
  using DTypeKV = typename Params::DTypeKV;
  static constexpr uint32_t NUM_STAGES_SMEM = 2;
  static constexpr uint32_t vec_size = std::max(16UL / sizeof(DTypeKV), HEAD_DIM / 32UL);
  static constexpr uint32_t bdx = HEAD_DIM / vec_size;
  static constexpr uint32_t bdy = GROUP_SIZE;
  static constexpr uint32_t num_threads = std::max(128U, bdx * bdy);
  static constexpr uint32_t bdz = num_threads / (bdx * bdy);
  static constexpr uint32_t tile_size_per_bdx =
      GROUP_SIZE == 1 ? (sizeof(DTypeKV) == 1 ? 2U : 4U) : 1U;
  // K+V buffer must also hold sync_state's float st.o (see kernel comment); take the max.
  // + 16 B: the per-block plan's scalar result, still 8 blocks/SM.
  static constexpr uint32_t smem_size =
      std::max(2 * NUM_STAGES_SMEM * tile_size_per_bdx * bdy * bdz * HEAD_DIM * sizeof(DTypeKV),
               bdz * bdy * HEAD_DIM * sizeof(float)) +
      std::max(tile_size_per_bdx * num_threads * sizeof(DTypeKV*), 2 * bdy * bdz * sizeof(float)) +
      4 * sizeof(uint32_t);  // per-block plan: batch_idx, chunk_start, chunk_size, n_chunks
  // [GLUE] One exact wave: blocks resident per SM when the whole grid is launched at once. 8 for the
  // 128-thread block (8 * 128 = 1024 of the 1536 threads/SM, 8 * 9232 B of the 100 KB smem/SM); the
  // host clamps the occupancy query to this so grid.x * num_kv_heads is exactly one full wave.
  static constexpr uint32_t kWaveBlocksPerSm = pa_wave_blocks_per_sm(bdx * bdy * bdz);
  static_assert(bdx <= 32);
  static auto kernel() {
    return paged_attention_kernel<NUM_STAGES_SMEM, tile_size_per_bdx, vec_size, bdx, bdy, bdz,
                                  AttentionVariant, Params>;
  }
};

// ============================== [GLUE] device plan + run for this driver ==============================

// [GLUE] Scratch memory only (grown on demand, reused by later launches); nothing computed from the
// inputs is kept between launches. Only the float partial-state scratch (tmp_v, tmp_s) is needed:
// the plan lives in shared memory now, so round 3's int scratch buffer and its extra cudaMalloc are
// gone, and nothing is copied between host and device per launch.
struct DecodeWorkspace {
  void* float_buffer = nullptr;  // device: tmp_v, tmp_s
  size_t float_size = 0;

  cudaError_t reserve(size_t float_bytes, cudaStream_t stream) {
    if (float_bytes > float_size) {
      FLASHINFER_CUDA_CALL(cudaStreamSynchronize(stream));
      FLASHINFER_CUDA_CALL(cudaFree(float_buffer));
      float_buffer = nullptr, float_size = 0;
      FLASHINFER_CUDA_CALL(cudaMalloc(&float_buffer, float_bytes));
      float_size = float_bytes;
    }
    return cudaSuccess;
  }
};

template <uint32_t GROUP_SIZE>
cudaError_t BatchDecodeWithPagedKVCachePlanAndRun(const half* q, const half* k_cache,
                                                  const half* v_cache, const int32_t* block_table,
                                                  const int32_t* seq_lens, float* out,
                                                  uint32_t batch_size, uint32_t num_qo_heads,
                                                  uint32_t num_kv_heads, uint32_t max_pages_per_seq,
                                                  float sm_scale, cudaStream_t stream) {
  using IdType = int32_t;
  using Params = BatchDecodeParams<half, half, float, IdType>;
  using AttentionVariant = DefaultAttention;
  using Config = BatchDecodeKernelConfig<GROUP_SIZE, PA_HEAD_DIM, AttentionVariant, Params>;
  constexpr uint32_t HEAD_DIM = PA_HEAD_DIM;
  constexpr uint32_t page_size = PA_PAGE_SIZE;
  static DecodeWorkspace workspace;

  // Cached device occupancy: the static one-wave grid is max_blocks / num_kv_heads blocks wide, so
  // no occupancy query and no kernel attribute call happen on the timed path.
  static uint32_t max_blocks = 0;
  if (max_blocks == 0) {
    int num_blocks_per_sm = 0, num_sm = 0, dev_id = 0;
    constexpr uint32_t num_block_threads = Config::bdx * Config::bdy * Config::bdz;
    FLASHINFER_CUDA_CALL(cudaGetDevice(&dev_id));
    FLASHINFER_CUDA_CALL(cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, dev_id));
    FLASHINFER_CUDA_CALL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &num_blocks_per_sm, Config::kernel(), num_block_threads, Config::smem_size));
    FLASHINFER_CUDA_CALL(cudaFuncSetAttribute(
        Config::kernel(), cudaFuncAttributeMaxDynamicSharedMemorySize, Config::smem_size));
    // Pin the grid to exactly one wave (8 blocks/SM x 142 SMs = 1136 blocks here): every SM holds the
    // same number of blocks, so the DRAM stream is fed evenly and the kernel has no tail. The query
    // result is clamped, not trusted (round 4 got 9 and launched 1272 blocks for 1136 units of work).
    const uint32_t per_sm = constexpr_min(constexpr_max((uint32_t)num_blocks_per_sm, 1U),
                                          Config::kWaveBlocksPerSm);
    max_blocks = constexpr_max(per_sm * (uint32_t)num_sm, 1U);
  }
  const uint32_t max_chunks = constexpr_max(max_blocks / num_kv_heads, 1U);

  // float scratch: tmp_v [item][GROUP_SIZE][HEAD_DIM], tmp_s [item][num_qo_heads]
  const size_t num_items = (size_t)max_chunks * num_kv_heads;
  const size_t s_offset = num_items * GROUP_SIZE * HEAD_DIM;
  const size_t float_workspace_size = (s_offset + num_items * num_qo_heads) * sizeof(float);
  FLASHINFER_CUDA_CALL(workspace.reserve(float_workspace_size, stream));

  float* tmp_v = static_cast<float*>(workspace.float_buffer);
  float* tmp_s = tmp_v + s_offset;

  // ---- run (the plan is computed inside every block; there is no plan kernel any more) ----
  paged_kv_t<half, IdType> paged_kv(num_kv_heads, page_size, HEAD_DIM, batch_size, QKVLayout::kNHD,
                                    const_cast<half*>(k_cache), const_cast<half*>(v_cache),
                                    const_cast<IdType*>(block_table), nullptr,
                                    const_cast<IdType*>(seq_lens));
  Params params;
  params.q = const_cast<half*>(q);
  params.paged_kv = paged_kv;
  params.o = tmp_v;
  params.lse = tmp_s;
  params.padded_batch_size = batch_size;  // (reused as the batch size of the per-block plan)
  params.num_qo_heads = num_qo_heads;
  params.q_stride_n = num_qo_heads * HEAD_DIM;
  params.q_stride_h = HEAD_DIM;
  params.sm_scale = sm_scale;
  params.request_indices = nullptr;
  params.kv_tile_indices = nullptr;
  params.o_indptr = nullptr;
  params.kv_chunk_size_ptr = nullptr;
  params.partition_kv = false;
  params.max_chunks = max_chunks;
  params.max_pages_per_seq = max_pages_per_seq;

  auto kernel = Config::kernel();
  kernel<<<dim3(max_chunks, num_kv_heads), dim3(Config::bdx, Config::bdy, Config::bdz),
           Config::smem_size, stream>>>(params);

  // ---- merge the per-chunk partial states (always; there is no unsplit path) ----
  return VariableLengthMergeStates<float, float, IdType>(
      tmp_v, tmp_s, out, nullptr, num_qo_heads, HEAD_DIM, num_kv_heads, batch_size, seq_lens,
      max_chunks, max_pages_per_seq, batch_size, nullptr, stream);
}

}  // namespace flashinfer

// The driver's entry point. Group sizes are those of FlashInfer's DISPATCH_GQA_GROUP_SIZE.
inline void launch_paged_attention(const __half* q, const __half* k_cache, const __half* v_cache,
                                   const int* block_table, const int* seq_lens, float* out, int batch,
                                   int num_q_heads, int num_kv_heads, int max_pages_per_seq, float scale,
                                   cudaStream_t stream) {
  cudaError_t status = cudaErrorInvalidValue;
#define PA_DISPATCH_GROUP_SIZE(N)                                                                  \
  case N:                                                                                          \
    status = flashinfer::BatchDecodeWithPagedKVCachePlanAndRun<N>(                                 \
        q, k_cache, v_cache, block_table, seq_lens, out, batch, num_q_heads, num_kv_heads,         \
        max_pages_per_seq, scale, stream);                                                         \
    break;
  switch (num_q_heads / num_kv_heads) {
    PA_DISPATCH_GROUP_SIZE(1)
    PA_DISPATCH_GROUP_SIZE(2)
    PA_DISPATCH_GROUP_SIZE(3)
    PA_DISPATCH_GROUP_SIZE(4)
    PA_DISPATCH_GROUP_SIZE(6)
    PA_DISPATCH_GROUP_SIZE(8)
    PA_DISPATCH_GROUP_SIZE(16)
    default:
      throw std::runtime_error("Unsupported GQA group size");
  }
#undef PA_DISPATCH_GROUP_SIZE
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
