// Paged-KV decode attention: FlashInfer's batch decode kernel adapted to this benchmark's driver.
// Only this file is editable.
//
// Source: https://github.com/flashinfer-ai/flashinfer (Apache-2.0, Copyright (c) 2023 by FlashInfer team),
// commit c15d50bcb39317db9d71ad658131693b67b24183. Extracted from include/flashinfer/attention/decode.cuh
// (BatchDecodeWithPagedKVCache*), cascade.cuh (VariableLengthMergeStates), scheduler.cuh (decode plan),
// state.cuh, page.cuh, cp_async.cuh, math.cuh, vec_dtypes.cuh, fastdiv.cuh and utils.cuh.
// Lines marked [GLUE] differ from upstream because of the driver's interface; see NOTES.md.
//
// How it works (this round: device-side plan + persistent work-stealing main kernel, and one work
// item = (sequence, token chunk) covering ALL kv heads, so each K/V row is read once):
//  * paged_attention_plan_kernel (1 block) reads seq_lens on the device, splits every sequence into
//    chunks of C pages and publishes the chunk table, o_indptr and a zeroed work counter. No host
//    sync, no host-side plan, no H2D copy: the host launches plan -> main -> merge back to back.
//  * paged_attention_kernel is persistent: grid = max_blocks (occupancy blocks/SM x SMs) blocks,
//    blockDim = (16, 32) = 512 threads. Each block pulls the next chunk from the device queue with
//    one atomicAdd, broadcasts it through shared memory, and streams the chunk's K/V rows (all 8 kv
//    heads of a token are contiguous in the cache) through a 5-stage cp.async pipeline of 4 tokens.
//    threadIdx.y is the q head, threadIdx.x (16 lanes) covers 8 of the 128 dims, so a warp half is
//    one q head and the shared-memory K/V reads broadcast. Per-thread online softmax state (o,m,d).
//  * PersistentVariableLengthMergeStatesKernel merges the partial states per (sequence, q head).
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
// [GLUE] target number of work items (token chunks) per resident block in the device-side plan.
constexpr int PA_ITEMS_TARGET = 6;
// [GLUE] One block owns a (sequence, token-chunk) item and computes every query head of it, so a
// K/V row is requested once per block instead of once per kv head. The block shape is fixed:
// 32 q heads (threadIdx.y) x 16 lanes (threadIdx.x) x 8 dims.
constexpr int PA_MAX_QO_HEADS = 32;  // threadIdx.y slots (all supported cases have <= 32 q heads)
constexpr int PA_MAX_KV_HEADS = 8;   // kv heads whose rows share one stage buffer
constexpr int PA_NUM_STAGES = 5;     // cp.async pipeline depth
constexpr int PA_TOK = 4;            // tokens per stage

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
  // [GLUE] For the dense table: indptr[b] = b * max_pages_per_seq (upstream: CSR offsets).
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
  uint32_t num_qo_heads;
  uint32_t num_kv_heads;
  IdType q_stride_n;
  IdType q_stride_h;
  float sm_scale;

  // [GLUE] device-side plan (written by paged_attention_plan_kernel) + work queue
  IdType* o_indptr;               // [batch_size + 1] chunk indptr of sequence b (item = chunk*num_kv_heads + h)
  const int32_t* chunk_seq;       // [max_chunks] sequence of each chunk
  const int32_t* chunk_start;     // [max_chunks] first token of the chunk inside the sequence
  const int32_t* chunk_end;       // [max_chunks] one past the last token of the chunk
  const uint32_t* n_items_ptr;    // [1] number of work items (chunks * num_kv_heads)
  int32_t* work_counter;          // [1] next work item to pull (zeroed by the plan kernel)
  uint32_t max_pages_per_seq;
  DTypeO* o_final;                // [batch][num_qo_heads][head_dim] merged output
  float* lse_final;               // optional merged lse

  __device__ __host__ BatchDecodeParams()
      : q(nullptr),
        paged_kv(),
        o(nullptr),
        lse(nullptr),
        num_qo_heads(0),
        num_kv_heads(0),
        q_stride_n(0),
        q_stride_h(0),
        sm_scale(0.0f),
        o_indptr(nullptr),
        chunk_seq(nullptr),
        chunk_start(nullptr),
        chunk_end(nullptr),
        n_items_ptr(nullptr),
        work_counter(nullptr),
        max_pages_per_seq(0),
        o_final(nullptr),
        lse_final(nullptr) {}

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

template <uint32_t vec_size, uint32_t bdx, uint32_t bdy, uint32_t num_smem_stages, typename DTypeIn,
          typename DTypeO, typename IdType>
__global__ void PersistentVariableLengthMergeStatesKernel(
    DTypeIn* __restrict__ V, float* __restrict__ S, IdType* indptr, DTypeO* __restrict__ v_merged,
    float* __restrict__ s_merged, uint32_t max_seq_len, uint32_t* __restrict__ seq_len_ptr,
    uint32_t num_heads, uint32_t group) {
  uint32_t tx = threadIdx.x, ty = threadIdx.y;
  uint32_t cta_id = blockIdx.x;
  uint32_t num_ctas = gridDim.x;
  const uint32_t seq_len = seq_len_ptr ? *seq_len_ptr : max_seq_len;
  uint32_t num_iters = ceil_div(seq_len * num_heads, num_ctas);
  constexpr uint32_t vec_bits = sizeof(DTypeIn) * vec_size * 8;
  constexpr uint32_t head_dim = vec_size * bdx;
  extern __shared__ uint8_t smem[];
  DTypeIn* v_smem = (DTypeIn*)smem;
  float* s_smem = (float*)(smem + num_smem_stages * bdy * head_dim * sizeof(DTypeIn));

#pragma unroll 1
  for (uint32_t i = cta_id; i < seq_len * num_heads; i += num_ctas) {
    // NOTE (Yilong): necessary to prevent hazard on smaller `num_index_sets`
    __syncthreads();

    uint32_t pos = i / num_heads;
    uint32_t head_idx = i % num_heads;
    // [GLUE] partial states are packed per work item, item = chunk * num_kv_heads + kv head, as
    //   V: [item][group][head_dim]   S: [item][num_qo_heads]
    // so for query head `head_idx` (kv head head_idx / group, local index head_idx % group) the
    // partial of chunk c sits at item = (indptr[pos] + c) * num_kv_heads + head_idx / group.
    // V: item * group * head_dim + (head_idx % group) * head_dim ==
    //    chunk * num_heads * head_dim + head_idx * head_dim (num_heads == num_kv_heads * group),
    //    i.e. a stride of num_heads * head_dim per chunk.
    // S: [item * num_qo_heads + head_idx], so one chunk further is num_kv_heads * num_heads floats.
    const uint32_t num_kv = num_heads / group;
    const uint32_t kvh = head_idx / group;
    const uint32_t v_item_stride = num_heads * head_dim;
    const uint32_t s_item_stride = num_kv * num_heads;
    DTypeIn* Vbase = V + (size_t)indptr[pos] * v_item_stride + head_idx * head_dim + tx * vec_size;
    const float* Sbase = S + (size_t)(indptr[pos] * num_kv + kvh) * num_heads + head_idx;
    state_t<vec_size> st;
    const uint32_t num_index_sets = indptr[pos + 1] - indptr[pos];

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
      v.cast_load(Vbase);
      v.store(v_merged + (pos * num_heads + head_idx) * head_dim + tx * vec_size);
      if (tx == 0 && ty == 0 && s_merged != nullptr) {
        s_merged[pos * num_heads + head_idx] = Sbase[0];
      }
      continue;
    }

#pragma unroll
    for (uint32_t iter = 0; iter < num_smem_stages; ++iter) {
      cp_async::pred_load<vec_bits, PrefetchMode::kPrefetch, SharedMemFillMode::kNoFill>(
          v_smem + (iter * bdy + ty) * head_dim + tx * vec_size,
          Vbase + (iter * bdy + ty) * v_item_stride,
          (iter * bdy + ty) < num_index_sets);
      cp_async::commit_group();
    }
#pragma unroll 4
    for (uint32_t iter = 0; iter < ceil_div(num_index_sets, bdy); ++iter) {
      if (iter % bdx == 0) {
        s_smem[ty * bdx + tx] =
            iter * bdy + (ty * bdx + tx) < num_index_sets
                ? Sbase[(iter * bdy + ty * bdx + tx) * s_item_stride]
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
          Vbase + ((iter + num_smem_stages) * bdy + ty) * v_item_stride,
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

template <typename DTypeIn, typename DTypeO, typename IdType>
cudaError_t VariableLengthMergeStates(DTypeIn* v, float* s, IdType* indptr, DTypeO* v_merged,
                                      float* s_merged, uint32_t max_seq_len, uint32_t* seq_len,
                                      uint32_t num_heads, uint32_t head_dim, uint32_t group,
                                      cudaStream_t stream = nullptr) {
  int dev_id = 0;
  int num_sms = 0;
  int num_blocks_per_sm = 0;
  FLASHINFER_CUDA_CALL(cudaGetDevice(&dev_id));
  FLASHINFER_CUDA_CALL(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev_id));

  constexpr uint32_t HEAD_DIM = PA_HEAD_DIM;
  constexpr uint32_t vec_size = std::max<size_t>(16U / sizeof(DTypeIn), HEAD_DIM / 32U);
  constexpr uint32_t bdx = HEAD_DIM / vec_size;
  constexpr uint32_t num_threads = 128;
  constexpr uint32_t bdy = num_threads / bdx;
  constexpr uint32_t num_smem_stages = 4;
  uint32_t smem_size =
      num_smem_stages * bdy * head_dim * sizeof(DTypeIn) + num_threads * sizeof(float);
  auto kernel = PersistentVariableLengthMergeStatesKernel<vec_size, bdx, bdy, num_smem_stages,
                                                          DTypeIn, DTypeO, IdType>;
  FLASHINFER_CUDA_CALL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&num_blocks_per_sm, kernel,
                                                                     num_threads, smem_size));
  num_blocks_per_sm = min(num_blocks_per_sm, ceil_div(max_seq_len * num_heads, num_sms));

  dim3 nblks(num_sms * num_blocks_per_sm);
  dim3 nthrs(bdx, bdy);
  void* args[] = {&v, &s, &indptr, &v_merged, &s_merged, &max_seq_len, &seq_len, &num_heads, &group};
  FLASHINFER_CUDA_CALL(
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
  FLASHINFER_CUDA_CALL(cudaLaunchKernel((void*)kernel, nblks, nthrs, args, smem_size, stream));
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
                                                             const uint32_t tx = threadIdx.x,
                                                             const uint32_t ty = threadIdx.y,
                                                             const uint32_t tz = threadIdx.z) {
  auto block = cg::this_thread_block();
  using DTypeQ = typename Params::DTypeQ;
  using DTypeKV = typename Params::DTypeKV;
  using DTypeO = typename Params::DTypeO;
  using IdType = typename Params::IdType;
  const DTypeQ* q = params.q;
  DTypeO* o = params.o;  // [GLUE] partial states: [item][local q head][head_dim]
  float* lse = params.lse;  // [GLUE] partial lse: [item][num_qo_heads]
  const auto paged_kv = params.paged_kv;
  const uint32_t num_qo_heads = params.num_qo_heads;
  const uint32_t num_kv_heads = params.num_kv_heads;
  const uint32_t n_items = *(params.n_items_ptr);  // written by the plan kernel

  constexpr uint32_t head_dim = bdx * vec_size;
  DTypeKV* k_smem = (DTypeKV*)smem;
  DTypeKV* v_smem = (DTypeKV*)(smem + num_stages_smem * tile_size_per_bdx * bdy * bdz * head_dim *
                                          sizeof(DTypeKV));
  constexpr uint32_t smem_kv_region =
      constexpr_max(2 * num_stages_smem * tile_size_per_bdx * bdy * bdz * head_dim * sizeof(DTypeKV),
                    bdz * bdy * head_dim * sizeof(float));
  constexpr uint32_t smem_extra =
      constexpr_max(tile_size_per_bdx * bdx * bdy * bdz * sizeof(DTypeKV*),
                    2 * bdy * bdz * sizeof(float));
  size_t* kv_offset_smem = (size_t*)(smem + smem_kv_region);
  float* smem_md = (float*)(smem + smem_kv_region);
  // [GLUE] work-item broadcast slot (one int per block), outside the K/V and offset regions.
  int32_t* item_smem = (int32_t*)(smem + smem_kv_region + smem_extra);

  constexpr uint32_t vec_bits = sizeof(DTypeKV) * vec_size * 8;
  static_assert(num_stages_smem <= bdx);
  const uint32_t q_stride_n = params.q_stride_n;
  const uint32_t q_stride_h = params.q_stride_h;
  const IdType last_indptr = (IdType)(paged_kv.batch_size * params.max_pages_per_seq);

  // Persistent block: pull one (chunk, kv head) item at a time from the device work queue.
  while (true) {
    block.sync();  // previous item's shared-memory reads are done
    if (tx == 0 && ty == 0 && tz == 0) {
      *item_smem = atomicAdd(params.work_counter, 1);
    }
    block.sync();  // broadcast the item to the whole block
    const int32_t item = *item_smem;
    if (item >= (int32_t)n_items) {
      break;
    }

    const uint32_t chunk_idx = (uint32_t)item / num_kv_heads;
    const uint32_t kv_head_idx = (uint32_t)item - chunk_idx * num_kv_heads;
    const uint32_t batch_idx = (uint32_t)params.chunk_seq[chunk_idx];
    const uint32_t qo_head_idx = kv_head_idx * bdy + ty;
    const uint32_t chunk_start = (uint32_t)params.chunk_start[chunk_idx];
    const uint32_t chunk_end = (uint32_t)params.chunk_end[chunk_idx];
    const uint32_t chunk_size = chunk_end - chunk_start;

    AttentionVariant variant(params, batch_idx, smem);
    vec_t<float, vec_size> q_vec;
    q_vec.cast_load(q + batch_idx * q_stride_n + qo_head_idx * q_stride_h + tx * vec_size);

    // preload k/v tiles
    uint32_t stage_idx = 0;
    uint32_t packed_page_iter_base =
        (uint32_t)((IdType)(batch_idx * params.max_pages_per_seq) * paged_kv.page_size) + chunk_start;
#pragma unroll
    for (uint32_t j = 0; j < tile_size_per_bdx; ++j) {
      uint32_t qq, r;
      paged_kv.page_size.divmod(packed_page_iter_base + ((j * bdz + tz) * bdy + ty) * bdx + tx, qq,
                                r);
      kv_offset_smem[((j * bdz + tz) * bdy + ty) * bdx + tx] =
          paged_kv.protective_get_kv_offset(qq, kv_head_idx, r, 0, last_indptr);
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
          uint32_t qq, r;
          paged_kv.page_size.divmod(
              packed_page_iter_base + ((iter + num_stages_smem) * tile_size_per_bdx * bdy * bdz +
                                       ((j * bdz + tz) * bdy + ty) * bdx + tx),
              qq, r);
          kv_offset_smem[((j * bdz + tz) * bdy + ty) * bdx + tx] =
              paged_kv.protective_get_kv_offset(qq, kv_head_idx, r, 0, last_indptr);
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
          v_smem + (stage_idx * bdz + tz) * bdy * tile_size_per_bdx * head_dim, s, stage_idx, st,
          tx);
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
      st.o[i] = variant.OutputTransform(params, st.o[i], batch_idx, /*qo_idx=*/0, qo_head_idx, st.m,
                                        st.d, /*scale=*/1.0f);
    }

    if (tz == 0) {
      st.o.cast_store(o + ((size_t)item * bdy + ty) * head_dim + tx * vec_size);
      // write lse
      if (lse != nullptr && tx == 0) {
        lse[(size_t)item * num_qo_heads + qo_head_idx] = st.get_lse();
      }
    }
  }
}

// The main kernel (upstream name: BatchDecodeWithPagedKVCacheKernel).
// [GLUE] Persistent grid (gridDim.x = resident blocks): each block loops over work items.
template <uint32_t num_stages_smem, uint32_t tile_size_per_bdx, uint32_t vec_size, uint32_t bdx,
          uint32_t bdy, uint32_t bdz, typename AttentionVariant, typename Params>
__global__ void paged_attention_kernel(const __grid_constant__ Params params) {
  extern __shared__ uint8_t smem[];
  BatchDecodeWithPagedKVCacheDevice<num_stages_smem, tile_size_per_bdx, vec_size, bdx, bdy, bdz,
                                    AttentionVariant>(params, smem);
}

// ============================== scheduler.cuh (device-side decode plan) ==============================

// [GLUE] Replaces upstream's host-side plan (PartitionPagedKVCacheBinarySearchMinNumPagePerBatch +
// DecodeSplitKVIndptr) plus the per-launch D2H copy of seq_lens and the H2D copy of the plan arrays.
// One block builds the whole plan on the device, so the host never synchronizes:
//   scratch layout (int32): [0] n_items, [1] n_chunks, [2] C_pages, [3] pad, then three arrays of
//   max_chunks entries (chunk_start, chunk_end, chunk_seq), then o_indptr[batch + 1], then
//   work_counter (last word). The host computes the same offsets from max_chunks.
// Every sequence b is cut into n_b = ceil_div(pages_b, C) chunks; chunk j covers token range
// [j*pages_b/n_b, (j+1)*pages_b/n_b) pages. Work item of (chunk, kv head h) is chunk*num_kv_heads + h
// (chunk-major, head-minor: the KV heads of one page range stay in flight together).
static __global__ void paged_attention_plan_kernel(
    const int32_t* __restrict__ seq_lens, uint32_t batch_size, uint32_t page_size,
    uint32_t num_kv_heads, uint32_t max_blocks, uint32_t items_target, uint32_t max_chunks,
    int32_t* __restrict__ scratch) {
  constexpr uint32_t kPlanThreads = 256;  // launch size
  constexpr uint32_t kMaxBatch = 1024;    // per-sequence scratch capacity
  const uint32_t tx = threadIdx.x;
  __shared__ uint32_t s_pages[kMaxBatch];
  __shared__ uint32_t s_nb[kMaxBatch];
  __shared__ uint32_t s_base[kMaxBatch + 1];
  __shared__ uint32_t s_red[kPlanThreads];
  __shared__ uint32_t s_C, s_nchunks;

  // pages per sequence (rounded up, at least one so short sequences still make a chunk)
  for (uint32_t b = tx; b < batch_size; b += kPlanThreads) {
    s_pages[b] = max(ceil_div((uint32_t)seq_lens[b], page_size), 1U);
  }
  __syncthreads();

  // total pages (block reduction)
  uint32_t local = 0;
  for (uint32_t b = tx; b < batch_size; b += kPlanThreads) local += s_pages[b];
  s_red[tx] = local;
  __syncthreads();
  for (uint32_t off = kPlanThreads / 2; off > 0; off /= 2) {
    if (tx < off) s_red[tx] += s_red[tx + off];
    __syncthreads();
  }
  if (tx == 0) {
    const uint32_t total_pages = s_red[0];
    // items_target chunks per resident block; no large minimum (a minimum of 64 pages leaves a long
    // tail for short sequences).
    const uint32_t C = max(1U, ceil_div(total_pages, items_target * max_blocks));
    s_C = C;
    scratch[2] = (int32_t)C;
  }
  __syncthreads();

  // chunks per sequence + serial exclusive scan by thread 0 (batch is small)
  const uint32_t C = s_C;
  for (uint32_t b = tx; b < batch_size; b += kPlanThreads) {
    s_nb[b] = (int32_t)ceil_div(s_pages[b], C);
  }
  __syncthreads();
  if (tx == 0) {
    uint32_t acc = 0;
    for (uint32_t b = 0; b < batch_size; ++b) {
      s_base[b] = acc;
      acc += (uint32_t)s_nb[b];
    }
    s_base[batch_size] = acc;  // one extra slot is available (kMaxBatch >= batch)
    s_nchunks = acc;
    scratch[1] = (int32_t)acc;
    scratch[0] = (int32_t)acc;  // one work item per chunk: it owns every kv head of its tokens
  }
  __syncthreads();

  const uint32_t n_chunks = s_nchunks;
  // fixed-stride layout so the host can compute the same pointers without knowing n_chunks
  int32_t* chunk_start_p = scratch + 4;
  int32_t* chunk_end_p = chunk_start_p + max_chunks;
  int32_t* chunk_seq_p = chunk_end_p + max_chunks;
  int32_t* o_indptr_p = chunk_seq_p + max_chunks;
  int32_t* work_counter_p = o_indptr_p + batch_size + 1;

  for (uint32_t b = tx; b <= batch_size; b += kPlanThreads) {
    if (b < batch_size) o_indptr_p[b] = (int32_t)s_base[b];
    else o_indptr_p[b] = (int32_t)n_chunks;
  }
  for (uint32_t b = tx; b < batch_size; b += kPlanThreads) {
    const uint32_t pages_b = s_pages[b];
    const uint32_t nb = (uint32_t)s_nb[b];
    const uint32_t base = s_base[b];
    const uint32_t len_b = (uint32_t)seq_lens[b];
    for (uint32_t j = 0; j < nb; ++j) {
      const uint32_t sp = (j * pages_b) / nb;
      const uint32_t ep = ((j + 1) * pages_b) / nb;
      chunk_start_p[base + j] = (int32_t)(sp * page_size);
      chunk_end_p[base + j] = (int32_t)min(ep * page_size, len_b);
      chunk_seq_p[base + j] = (int32_t)b;
    }
  }
  __syncthreads();
  if (tx == 0) {
    *work_counter_p = 0;  // must be reset on every launch
  }
}

// Thread-block shape and shared-memory size of the decode kernel.
// [GLUE] This round: one block owns a (sequence, token-chunk) work item and computes ALL query heads
// of it, so a K/V row is requested once per block instead of once per KV head. blockDim =
// (bdx, bdy) = (16, 32): threadIdx.y is the query head (one slot per head, no head stepping) and
// threadIdx.x covers 8 of the 128 head dims, so a warp half holds one q head (two halves = two q
// heads of the same KV head for GROUP_SIZE >= 2, which makes the shared-memory K/V reads broadcast).
template <uint32_t GROUP_SIZE, uint32_t HEAD_DIM, typename AttentionVariant, typename Params>
struct BatchDecodeKernelConfig {
  using DTypeKV = typename Params::DTypeKV;
  static constexpr uint32_t NUM_STAGES_SMEM = PA_NUM_STAGES;  // 5 stages of TOK tokens
  static constexpr uint32_t TOK = PA_TOK;                     // tokens per stage
  static constexpr uint32_t vec_size = 8;                     // 8 halves = 16 B per thread
  static constexpr uint32_t bdx = HEAD_DIM / vec_size;         // 16 lanes per q head
  static constexpr uint32_t bdy = PA_MAX_QO_HEADS;             // 32 q heads per block
  static constexpr uint32_t bdz = 1;
  static constexpr uint32_t num_threads = bdx * bdy;           // 512
  static constexpr uint32_t max_kv_heads = PA_MAX_KV_HEADS;    // 8
  static constexpr uint32_t stage_halves = TOK * max_kv_heads * HEAD_DIM;
  static constexpr uint32_t smem_size = 2 * NUM_STAGES_SMEM * stage_halves * sizeof(DTypeKV);
  static_assert(bdx * bdy <= 1024);
  static_assert(num_threads % TOK == 0);
  static auto kernel() {
    return paged_attention_kernel<NUM_STAGES_SMEM, TOK, vec_size, bdx, bdy, AttentionVariant,
                                  Params>;
  }
};

// [GLUE] int32 words the device plan needs for the worst case (n_chunks <= max_chunks_bound).
inline size_t PagedAttentionPlanScratchInts(size_t max_chunks, size_t batch_size) {
  return 4 + 3 * max_chunks + (batch_size + 1) + 1;
}

// [GLUE] Resident blocks of the persistent main kernel (occupancy blocks/SM x SMs). Depends only on
// the kernel configuration, so it is cached in a function-local static (no per-launch host work).
template <uint32_t GROUP_SIZE, uint32_t HEAD_DIM, typename AttentionVariant, typename Params>
inline cudaError_t BatchDecodeMaxBlocks(uint32_t& max_blocks) {
  using Config = BatchDecodeKernelConfig<GROUP_SIZE, HEAD_DIM, AttentionVariant, Params>;
  static int cached_blocks_per_sm = -1;
  static int cached_num_sm = 0;
  if (cached_blocks_per_sm < 0) {
    int dev_id = 0, num_sm = 0, blocks_per_sm = 0;
    FLASHINFER_CUDA_CALL(cudaGetDevice(&dev_id));
    FLASHINFER_CUDA_CALL(cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, dev_id));
    FLASHINFER_CUDA_CALL(cudaFuncSetAttribute(Config::kernel(),
                                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                                              Config::smem_size));
    FLASHINFER_CUDA_CALL(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm, Config::kernel(), Config::num_threads, Config::smem_size));
    cached_blocks_per_sm = blocks_per_sm;
    cached_num_sm = num_sm;
  }
  max_blocks = (uint32_t)(cached_blocks_per_sm * cached_num_sm);
  return cudaSuccess;
}

// ============================== decode.cuh (device code) ==============================

// Shared-memory layout of one stage: [token][kv][head_dim] halves (the same linear order as the
// cache's own [page][slot][kv][dim] row, so the cp.async destination offset is the row offset).
template <uint32_t NUM_STAGES, uint32_t TOK, uint32_t vec_size, uint32_t bdx, uint32_t bdy,
          typename AttentionVariant, typename Params>
__device__ __forceinline__ void BatchDecodeWithPagedKVCacheDevice(const Params& params,
                                                                 uint8_t smem[]) {
  auto block = cg::this_thread_block();
  using DTypeKV = typename Params::DTypeKV;
  using DTypeO = typename Params::DTypeO;
  using IdType = typename Params::IdType;
  constexpr uint32_t head_dim = bdx * vec_size;              // 128
  constexpr uint32_t threads_per_token = (bdx * bdy) / TOK;   // 128 threads per token row

  const uint32_t tid = threadIdx.y * bdx + threadIdx.x;
  const uint32_t tx = threadIdx.x;
  const uint32_t lane_dim = tx * vec_size;
  const uint32_t qo_head = threadIdx.y;

  const uint32_t num_qo_heads = params.num_qo_heads;
  const uint32_t num_kv_heads = params.num_kv_heads;
  const uint32_t group = num_qo_heads / num_kv_heads;
  const uint32_t n_items = *(params.n_items_ptr);  // one item per chunk (all kv heads of it)
  const float sm_scale_log2 = params.sm_scale * math::log2e;
  const uint32_t q_stride_n = (uint32_t)params.q_stride_n;
  const uint32_t q_stride_h = (uint32_t)params.q_stride_h;
  const DTypeKV* __restrict__ k_data = params.paged_kv.k_data;
  const DTypeKV* __restrict__ v_data = params.paged_kv.v_data;
  const IdType* __restrict__ block_table = params.paged_kv.indices;

  const uint32_t row_halves = num_kv_heads * head_dim;  // one token, all kv heads
  const uint32_t stage_halves = TOK * row_halves;
  const size_t page_halves = (size_t)PA_PAGE_SIZE * row_halves;
  DTypeKV* k_smem = (DTypeKV*)smem;
  DTypeKV* v_smem = k_smem + NUM_STAGES * stage_halves;

  // cp.async producer mapping: threads_per_token threads cover one token row, vec_size halves each
  // (idle when num_kv_heads < threads_per_token / bdx == max_kv_heads).
  const uint32_t l_token = tid / threads_per_token;
  const uint32_t l_sub = tid % threads_per_token;
  const uint32_t l_kv = l_sub / bdx;
  const uint32_t l_off = l_kv * head_dim + (l_sub % bdx) * vec_size;
  const bool l_active = (l_kv < num_kv_heads);

  // consumer mapping: 16 lanes cover the 128 dims of one q head; extra heads (num_qo_heads < 32)
  // read a clamped q row and skip the store so no warp ever diverges on the shuffles.
  const uint32_t q_safe = min(qo_head, num_qo_heads - 1);
  const uint32_t kv_head = q_safe / group;
  const bool q_valid = (qo_head < num_qo_heads);

  __shared__ int32_t item_smem;

  while (true) {
    cp_async::wait_group<0>();
    block.sync();  // previous item's shared-memory reads are done
    if (tid == 0) item_smem = atomicAdd(params.work_counter, 1);
    block.sync();  // broadcast the item to the whole block
    const int32_t item = item_smem;
    if (item >= (int32_t)n_items) break;

    const uint32_t batch_idx = (uint32_t)params.chunk_seq[item];
    const uint32_t chunk_start = (uint32_t)params.chunk_start[item];  // page aligned
    const uint32_t chunk_end = (uint32_t)params.chunk_end[item];
    const uint32_t n_iter = ceil_div(chunk_end - chunk_start, TOK);
    const IdType* btab = block_table + (size_t)batch_idx * params.max_pages_per_seq;

    vec_t<float, vec_size> q_vec;
    q_vec.cast_load(params.q + (size_t)batch_idx * q_stride_n + (size_t)q_safe * q_stride_h +
                    lane_dim);

    state_t<vec_size> st;

    // One cp.async group per stage: K (no fill) and V (zero fill) of TOK tokens, all kv heads.
    auto issue_stage = [&](uint32_t stage_idx) {
      const uint32_t sbuf = (stage_idx % NUM_STAGES) * stage_halves;
      const uint32_t t = chunk_start + stage_idx * TOK + l_token;
      const bool valid = l_active && (t < chunk_end);
      const uint32_t page = valid ? max((uint32_t)__ldg(btab + (t >> 4)), 0U) : 0U;
      const size_t goff =
          (size_t)page * page_halves + (size_t)(t & (PA_PAGE_SIZE - 1)) * row_halves + l_off;
      const uint32_t soff = sbuf + l_token * row_halves + l_off;
      cp_async::pred_load<128, PrefetchMode::kPrefetch, SharedMemFillMode::kNoFill>(
          k_smem + soff, k_data + goff, valid);
      cp_async::pred_load<128, PrefetchMode::kPrefetch, SharedMemFillMode::kFillZero>(
          v_smem + soff, v_data + goff, valid);
      cp_async::commit_group();
    };

#pragma unroll
    for (uint32_t i = 0; i < NUM_STAGES - 1; ++i) issue_stage(i);

    for (uint32_t s = 0; s < n_iter; ++s) {
      issue_stage(s + NUM_STAGES - 1);  // refills buffer (s-1) % NUM_STAGES
      cp_async::wait_group<NUM_STAGES - 2>();
      block.sync();

      const uint32_t sbuf = (s % NUM_STAGES) * stage_halves;
      const DTypeKV* kp = k_smem + sbuf + kv_head * head_dim + lane_dim;
      const DTypeKV* vp = v_smem + sbuf + kv_head * head_dim + lane_dim;
      const uint32_t t0 = chunk_start + s * TOK;
      const float m_prev = st.m;
      float m_new = m_prev;
      float sj[TOK];
#pragma unroll
      for (uint32_t j = 0; j < TOK; ++j) {
        vec_t<float, vec_size> k_vec;
        k_vec.cast_load(kp + j * row_halves);
        float dot = 0.f;
#pragma unroll
        for (uint32_t i = 0; i < vec_size; ++i) dot += q_vec[i] * k_vec[i];
#pragma unroll
        for (uint32_t off = bdx / 2; off > 0; off /= 2) dot += math::shfl_xor_sync(dot, off);
        // Rows past the sequence hold garbage in K (kNoFill) and -1 pages: mask them out.
        sj[j] = (t0 + j < chunk_end) ? dot * sm_scale_log2 : -math::inf;
        m_new = max(m_new, sj[j]);
      }
      const float m_scaled = max(m_new, -cuda::std::numeric_limits<float>::max());
      const float o_scale = math::ptx_exp2(max(m_prev - m_scaled, -math::inf));
      st.m = m_new;
      st.d *= o_scale;
#pragma unroll
      for (uint32_t j = 0; j < TOK; ++j) {
        sj[j] = math::ptx_exp2(sj[j] - m_scaled);
        st.d += sj[j];
      }
#pragma unroll
      for (uint32_t i = 0; i < vec_size; ++i) st.o[i] *= o_scale;
#pragma unroll
      for (uint32_t j = 0; j < TOK; ++j) {
        vec_t<float, vec_size> v_vec;
        v_vec.cast_load(vp + j * row_halves);
#pragma unroll
        for (uint32_t i = 0; i < vec_size; ++i) st.o[i] += sj[j] * v_vec[i];
      }
      block.sync();  // stage buffer is free for the next issue
    }

    // Partial state of (chunk, q head): normalised o plus the lse; the merge kernel combines them
    // with weight exp(lse - max), i.e. it expects d == 1 per partial.
    const float d_rcp = (st.m != -math::inf) ? math::ptx_rcp(st.d) : 0.f;
    if (q_valid) {
      vec_t<float, vec_size> o_out;
#pragma unroll
      for (uint32_t i = 0; i < vec_size; ++i) o_out[i] = st.o[i] * d_rcp;
      o_out.store(params.o + (size_t)item * num_qo_heads * head_dim +
                  (size_t)qo_head * head_dim + lane_dim);
      if (tx == 0) {
        params.lse[(size_t)item * num_kv_heads * num_qo_heads +
                   (size_t)kv_head * num_qo_heads + qo_head] = st.get_lse();
      }
    }
  }
}

// The main kernel (upstream name: BatchDecodeWithPagedKVCacheKernel).
// [GLUE] Persistent grid (gridDim.x = resident blocks): each block loops over chunk items.
template <uint32_t NUM_STAGES, uint32_t TOK, uint32_t vec_size, uint32_t bdx, uint32_t bdy,
          typename AttentionVariant, typename Params>
__global__ void paged_attention_kernel(const __grid_constant__ Params params) {
  extern __shared__ uint8_t smem[];
  BatchDecodeWithPagedKVCacheDevice<NUM_STAGES, TOK, vec_size, bdx, bdy, AttentionVariant>(
      params, smem);
}

// ============================== decode.cuh (dispatch) ==============================

// [GLUE] Launches the device plan kernel, the persistent main kernel and the merge kernel, in that
// order on the caller's stream. No host synchronisation and no host-side plan.
template <uint32_t GROUP_SIZE, uint32_t HEAD_DIM, typename AttentionVariant, typename Params>
cudaError_t BatchDecodeWithPagedKVCacheDispatched(Params params, int32_t* plan_scratch,
                                                  uint32_t max_chunks_bound, float* tmp_v,
                                                  float* tmp_s, uint32_t max_blocks,
                                                  cudaStream_t stream) {
  using Config = BatchDecodeKernelConfig<GROUP_SIZE, HEAD_DIM, AttentionVariant, Params>;
  const uint32_t num_qo_heads = params.num_qo_heads;
  const uint32_t num_kv_heads = params.paged_kv.num_heads;
  const uint32_t batch_size = params.paged_kv.batch_size;
  const uint32_t smem_size = Config::smem_size;
  auto kernel = Config::kernel();
  FLASHINFER_CUDA_CALL(
      cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

  // ---- plan (device, 1 block) ----
  paged_attention_plan_kernel<<<1, 256, 0, stream>>>(
      params.paged_kv.kv_len, batch_size, (uint32_t)params.paged_kv.page_size, num_kv_heads,
      max_blocks, (uint32_t)PA_ITEMS_TARGET, max_chunks_bound, plan_scratch);
  FLASHINFER_CUDA_CALL(cudaGetLastError());

  // ---- run (persistent work-stealing kernel) ----
  params.o = tmp_v;
  params.lse = tmp_s;
  dim3 nblks(max_blocks);
  dim3 nthrs(Config::bdx, Config::bdy, Config::bdz);
  void* args[] = {(void*)&params};
  FLASHINFER_CUDA_CALL(cudaLaunchKernel((void*)kernel, nblks, nthrs, args, smem_size, stream));

  // ---- merge the partial states of every (sequence, query head) ----
  FLASHINFER_CUDA_CALL(VariableLengthMergeStates(tmp_v, tmp_s, params.o_indptr, params.o_final,
                                                 params.lse_final, batch_size, nullptr, num_qo_heads,
                                                 HEAD_DIM, GROUP_SIZE, stream));
  return cudaSuccess;
}

// ============================== [GLUE] plan + run for this driver ==============================

// [GLUE] Stands in for the float/int workspace buffers a FlashInfer caller allocates once and
// passes to plan() and run(). Scratch memory only (grown on demand, reused by later launches);
// nothing computed from the inputs is kept between launches.
struct DecodeWorkspace {
  void* float_buffer = nullptr;  // device: tmp_v, tmp_s
  void* int_buffer = nullptr;    // device: plan arrays + work counter
  size_t float_size = 0, int_size = 0;

  cudaError_t reserve(size_t float_bytes, size_t int_bytes, cudaStream_t stream) {
    if (float_bytes > float_size) {
      FLASHINFER_CUDA_CALL(cudaStreamSynchronize(stream));
      FLASHINFER_CUDA_CALL(cudaFree(float_buffer));
      float_buffer = nullptr, float_size = 0;
      FLASHINFER_CUDA_CALL(cudaMalloc(&float_buffer, float_bytes));
      float_size = float_bytes;
    }
    if (int_bytes > int_size) {
      FLASHINFER_CUDA_CALL(cudaStreamSynchronize(stream));
      FLASHINFER_CUDA_CALL(cudaFree(int_buffer));
      int_buffer = nullptr, int_size = 0;
      FLASHINFER_CUDA_CALL(cudaMalloc(&int_buffer, int_bytes));
      int_size = int_bytes;
    }
    return cudaSuccess;
  }
};

// Follows csrc/batch_decode.cu: BatchDecodeWithPagedKVCachePlan (DecodePlanImpl) and then
// BatchDecodeWithPagedKVCacheRun, except that the plan is built on the device (paged_attention_plan_kernel)
// so the host path never synchronises.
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
  constexpr uint32_t HEAD_DIM = PA_HEAD_DIM;
  constexpr uint32_t page_size = PA_PAGE_SIZE;
  static DecodeWorkspace workspace;
  if (batch_size > 1024) {
    return cudaErrorInvalidValue;  // the device plan's per-sequence scratch holds 1024 sequences
  }

  uint32_t max_blocks = 0;
  FLASHINFER_CUDA_CALL(
      (BatchDecodeMaxBlocks<GROUP_SIZE, HEAD_DIM, AttentionVariant, Params>(max_blocks)));

  // worst-case plan size (the plan's C guarantees n_chunks <= max_chunks_bound)
  const size_t max_chunks_bound = (size_t)PA_ITEMS_TARGET * max_blocks + batch_size;
  const size_t max_items_bound = max_chunks_bound * num_kv_heads;
  const size_t int_workspace_size =
      PagedAttentionPlanScratchInts(max_chunks_bound, batch_size) * sizeof(IdType);
  const size_t v_offset = 0;
  const size_t s_offset = v_offset + max_items_bound * GROUP_SIZE * HEAD_DIM;
  const size_t float_workspace_size = (s_offset + max_items_bound * num_qo_heads) * sizeof(float);
  FLASHINFER_CUDA_CALL(workspace.reserve(float_workspace_size, int_workspace_size, stream));

  IdType* int_d = static_cast<IdType*>(workspace.int_buffer);
  IdType* chunk_start_d = int_d + 4;
  IdType* chunk_end_d = chunk_start_d + max_chunks_bound;
  IdType* chunk_seq_d = chunk_end_d + max_chunks_bound;
  IdType* o_indptr_d = chunk_seq_d + max_chunks_bound;
  IdType* work_counter_d = o_indptr_d + batch_size + 1;

  paged_kv_t<half, IdType> paged_kv(num_kv_heads, page_size, HEAD_DIM, batch_size, QKVLayout::kNHD,
                                    const_cast<half*>(k_cache), const_cast<half*>(v_cache),
                                    const_cast<IdType*>(block_table), nullptr,
                                    const_cast<IdType*>(seq_lens));
  Params params;
  params.q = const_cast<half*>(q);
  params.paged_kv = paged_kv;
  params.o = nullptr;  // set by the dispatcher (partial states)
  params.lse = nullptr;
  params.num_qo_heads = num_qo_heads;
  params.num_kv_heads = num_kv_heads;
  params.q_stride_n = num_qo_heads * HEAD_DIM;
  params.q_stride_h = HEAD_DIM;
  params.sm_scale = sm_scale;
  params.o_indptr = o_indptr_d;
  params.chunk_seq = chunk_seq_d;
  params.chunk_start = chunk_start_d;
  params.chunk_end = chunk_end_d;
  params.n_items_ptr = (const uint32_t*)int_d;
  params.work_counter = work_counter_d;
  params.max_pages_per_seq = max_pages_per_seq;
  params.o_final = out;
  params.lse_final = nullptr;

  float* tmp_v = static_cast<float*>(workspace.float_buffer) + v_offset;
  float* tmp_s = static_cast<float*>(workspace.float_buffer) + s_offset;
  return BatchDecodeWithPagedKVCacheDispatched<GROUP_SIZE, HEAD_DIM, AttentionVariant>(
      params, int_d, (uint32_t)max_chunks_bound, tmp_v, tmp_s, max_blocks, stream);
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
