// W4A16 GEMM: the starting kernel is Marlin (IST-DASLab/marlin, commit 1f25790, Apache-2.0), an expert kernel for
// FP16 activations x 4-bit weights, placed behind this benchmark's kernel.cuh interface. The Marlin kernel template is
// named w4a16_gemm_kernel here (profiling selects the kernel by that name). Only this file is editable.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <stdexcept>
#include <vector>
// ---- Marlin (upstream marlin_cuda_kernel.cu) ----
/*
 * Copyright (C) Marlin.2024 Elias Frantar (elias.frantar@ist.ac.at)
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *         http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */


#ifndef MARLIN_CUDA_KERNEL_CUH
#define MARLIN_CUDA_KERNEL_CUH


#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <iostream>


__host__ __device__ constexpr int ceildiv(int a, int b) {
  return (a + b - 1) / b;
}

// Instances of `Vec` are used to organize groups of >>registers<<, as needed for instance as inputs to tensor core
// operations. Consequently, all corresponding index accesses must be compile-time constants, which is why we
// extensively use `#pragma unroll` throughout the kernel code to guarantee this.
template <typename T, int n>
struct Vec {
  T elems[n];
  __device__ T& operator[](int i) {
    return elems[i];
  }
};

using I4 = Vec<int, 4>;

// Matrix fragments for tensor core instructions; their precise layout is documented here: 
// https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#matrix-fragments-for-mma-m16n8k16-with-floating-point-type
using FragA = Vec<half2, 4>;
using FragB = Vec<half2, 2>;
using FragC = Vec<float, 4>;
using FragS = Vec<half2, 1>; // quantization scales

// Predicated asynchronous global->shared copy; used for inputs A where we apply predication to handle batchsizes that
// are not multiples of 16.
__device__ inline void cp_async4_pred(void* smem_ptr, const void* glob_ptr, bool pred = true) {
  const int BYTES = 16;
  uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
    "{\n"
    "   .reg .pred p;\n"
    "   setp.ne.b32 p, %0, 0;\n"
    "   @p cp.async.cg.shared.global [%1], [%2], %3;\n"
    "}\n" :: "r"((int) pred), "r"(smem), "l"(glob_ptr), "n"(BYTES)
  );
}

// Asynchronous global->shared copy with a cache hint indicating that the values may be evicted immediately; used for
// quantized weights B, which are only accessed precisely once and should thus not pollute the L2 cache which we need
// for inputs A and outputs C. 
__device__ inline void cp_async4_stream(void* smem_ptr, const void* glob_ptr) {
  const int BYTES = 16;
  uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
    "{\n"
    "   .reg .b64 p;\n"
    "   createpolicy.fractional.L2::evict_first.b64 p, 1.0;"
    "   cp.async.cg.shared.global.L2::cache_hint [%0], [%1], %2, p;\n"
    "}\n" :: "r"(smem), "l"(glob_ptr), "n"(BYTES)
  );
}

// Async copy fence.
__device__ inline void cp_async_fence() {
  asm volatile("cp.async.commit_group;\n" ::);
}

// Wait until at most `n` async copy stages are still pending.
template <int n>
__device__ inline void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(n));
}

// m16n8k16 tensor core mma instruction with fp16 inputs and fp32 output/accumulation.
__device__ inline void mma(const FragA& a_frag, const FragB& frag_b, FragC& frag_c) {
  const uint32_t* a = reinterpret_cast<const uint32_t*>(&a_frag);
  const uint32_t* b = reinterpret_cast<const uint32_t*>(&frag_b);
  float* c = reinterpret_cast<float*>(&frag_c);
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
    : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
    :  "r"(a[0]),  "r"(a[1]),  "r"(a[2]),  "r"(a[3]),  "r"(b[0]),  "r"(b[1]),
       "f"(c[0]),  "f"(c[1]),  "f"(c[2]),  "f"(c[3])
  );
}

// Instruction for loading a full 16x16 matrix fragment of operand A from shared memory, directly in tensor core layout.
__device__ inline void ldsm4(FragA& frag_a, const void* smem_ptr) {
  uint32_t* a = reinterpret_cast<uint32_t*>(&frag_a);
  uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
    : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(smem)
  );
}

// Lookup-table based 3-input logical operation; explicitly used for dequantization as the compiler does not seem to
// automatically recognize it in all cases. 
template <int lut>
__device__ inline int lop3(int a, int b, int c) {
  int res;
  asm volatile(
    "lop3.b32 %0, %1, %2, %3, %4;\n"
    : "=r"(res) : "r"(a), "r"(b), "r"(c), "n"(lut)
  );
  return res;
}

// Efficiently dequantize an int32 value into a full B-fragment of 4 fp16 values.
// We mostly follow the strategy in the link below, with some small changes:
// https://github.com/NVIDIA/FasterTransformer/blob/main/src/fastertransformer/cutlass_extensions/include/cutlass_extensions/interleaved_numeric_conversion.h
__device__ inline FragB dequant(int q) {
  const int LO = 0x000f000f;
  const int HI = 0x00f000f0;
  const int EX = 0x64006400;
  // Guarantee that the `(a & b) | c` operations are LOP3s.
  int lo = lop3<(0xf0 & 0xcc) | 0xaa>(q, LO, EX);
  int hi = lop3<(0xf0 & 0xcc) | 0xaa>(q, HI, EX);
  // We want signed int4 outputs, hence we fuse the `-8` symmetric zero point directly into `SUB` and `ADD`.
  const int SUB = 0x64086408;
  const int MUL = 0x2c002c00;
  const int ADD = 0xd480d480;
  FragB frag_b;
  frag_b[0] = __hsub2(
    *reinterpret_cast<half2*>(&lo),
    *reinterpret_cast<const half2*>(&SUB)
  );
  frag_b[1] = __hfma2(
    *reinterpret_cast<half2*>(&hi),
    *reinterpret_cast<const half2*>(&MUL), *reinterpret_cast<const half2*>(&ADD)
  );
  return frag_b;
}

// Multiply dequantized values by the corresponding quantization scale; used only for grouped quantization.
__device__ inline void scale(FragB& frag_b, FragS& frag_s, int i) {
  half2 s = __half2half2(reinterpret_cast<__half*>(&frag_s)[i]);
  frag_b[0] = __hmul2(frag_b[0], s);
  frag_b[1] = __hmul2(frag_b[1], s);
}

// Wait until barrier reaches `count`, then lock for current threadblock.
__device__ inline void barrier_acquire(int* lock, int count) {
  if (threadIdx.x == 0) {
    int state = -1;
    do
      // Guarantee that subsequent writes by this threadblock will be visible globally.
      asm volatile ("ld.global.acquire.gpu.b32 %0, [%1];\n" : "=r"(state) : "l"(lock));
    while (state != count);
  }
  __syncthreads();
}

// Release barrier and increment visitation count.
__device__ inline void barrier_release(int* lock, bool reset = false) {
  __syncthreads();
  if (threadIdx.x == 0) {
    if (reset) {
      lock[0] = 0;
      return;
    }
    int val = 1;
    // Make sure that all writes since acquiring this barrier are visible globally, while releasing the barrier. 
    asm volatile ("fence.acq_rel.gpu;\n");
    asm volatile ("red.relaxed.gpu.global.add.s32 [%0], %1;\n" : : "l"(lock), "r"(val)); 
  }
}


template <
  const int threads, // number of threads in a threadblock
  const int thread_m_blocks, // number of 16x16 blocks in the m dimension (batchsize) of the threadblock 
  const int thread_n_blocks, // same for n dimension (output) 
  const int thread_k_blocks, // same for k dimension (reduction)
  const int stages, // number of stages for the async global->shared fetch pipeline
  const int group_blocks = -1 // number of consecutive 16x16 blocks with a separate quantization scale
>
__global__ void w4a16_gemm_kernel(
  const int4* __restrict__ A, // fp16 input matrix of shape mxk 
  const int4* __restrict__ B, // 4bit quantized weight matrix of shape kxn 
        int4* __restrict__ C, // fp16 output buffer of shape mxn
  const int4* __restrict__ s, // fp16 quantization scales of shape (k/groupsize)xn 
  int  prob_m, // batch dimension m
  int  prob_n, // output dimension n
  int  prob_k, // reduction dimension k
  int* locks // extra global storage for barrier synchronization 
) {
  // Each threadblock processes one "stripe" of the B matrix with (roughly) the same size, which might involve multiple 
  // column "slices" (of width 16 * `thread_n_blocks`). Stripes are defined as shown in the 3x3 matrix 5 SM example: 
  //   0 1 3 
  //   0 2 3
  //   1 2 4
  // While this kind of partitioning makes things somewhat more complicated, it ensures good utilization of all SMs
  // for many kinds of shape and GPU configurations, while requiring as few slow global cross-threadblock reductions as 
  // possible.
  
  // For larger GEMMs we run multiple batchsize 64 versions in parallel for a better partitioning with less reductions
  int parallel = 1;
  if (prob_m > 16 * thread_m_blocks) {
    parallel = prob_m / (16 * thread_m_blocks);
    prob_m = 16 * thread_m_blocks;
  }

  int k_tiles = prob_k / 16 / thread_k_blocks;
  int n_tiles = prob_n / 16 / thread_n_blocks;
  int iters = ceildiv(k_tiles * n_tiles * parallel, gridDim.x);
  // Ensure that the number of tiles in each stripe is a multiple of the groupsize; this avoids an annoying special case
  // where a stripe starts in the middle of group.
  if (group_blocks != -1)
    iters = (group_blocks / thread_k_blocks) * ceildiv(iters, (group_blocks / thread_k_blocks));

  int slice_row = (iters * blockIdx.x) % k_tiles;
  int slice_col_par = (iters * blockIdx.x) / k_tiles;
  int slice_col = slice_col_par;
  int slice_iters; // number of threadblock tiles in the current slice
  int slice_count = 0; // total number of active threadblocks in the current slice
  int slice_idx; // index of threadblock in current slice; numbered bottom to top

  // We can easily implement parallel problem execution by just remapping indices and advancing global pointers
  if (slice_col_par >= n_tiles) {
    A += (slice_col_par / n_tiles) * 16 * thread_m_blocks * prob_k / 8;
    C += (slice_col_par / n_tiles) * 16 * thread_m_blocks * prob_n / 8;
    locks += (slice_col_par / n_tiles) * n_tiles;
    slice_col = slice_col_par % n_tiles;
  }

  // Compute all information about the current slice which is required for synchronization.
  auto init_slice = [&] () {
    slice_iters = iters * (blockIdx.x + 1) - (k_tiles * slice_col_par + slice_row);
    if (slice_iters < 0 || slice_col_par >= n_tiles * parallel)
      slice_iters = 0;
    if (slice_iters == 0)
      return;
    if (slice_row + slice_iters > k_tiles) 
      slice_iters = k_tiles - slice_row;
    slice_count = 1;
    slice_idx = 0;
    int col_first = iters * ceildiv(k_tiles * slice_col_par, iters);
    if (col_first <= k_tiles * (slice_col_par + 1)) {
      int col_off = col_first - k_tiles * slice_col_par;
      slice_count = ceildiv(k_tiles - col_off, iters);
      if (col_off > 0)
        slice_count++;
      int delta_first = iters * blockIdx.x - col_first;
      if (delta_first < 0 || (col_off == 0 && delta_first == 0))
        slice_idx = slice_count - 1;
      else {
        slice_idx = slice_count - 1 - delta_first / iters;
        if (col_off > 0)
          slice_idx--;
      }
    }
    if (slice_col == n_tiles) {
      A += 16 * thread_m_blocks * prob_k / 8;
      C += 16 * thread_m_blocks * prob_n / 8;
      locks += n_tiles;
      slice_col = 0;
    }
  };
  init_slice();

  int a_gl_stride = prob_k / 8; // stride of the A matrix in global memory
  // We typically use `constexpr` to indicate that this value is a compile-time constant
  constexpr int a_sh_stride = 16 * thread_k_blocks / 8; // stride of an A matrix tile in shared memory
  constexpr int a_gl_rd_delta_o = 16 * thread_k_blocks / 8; // delta between subsequent A tiles in global memory
  int a_gl_rd_delta_i = a_gl_stride * (threads / a_gl_rd_delta_o); // between subsequent accesses within a tile
  constexpr int a_sh_wr_delta = a_sh_stride * (threads / a_gl_rd_delta_o); // between shared memory writes
  constexpr int a_sh_rd_delta_o = 2 * ((threads / 32) / (thread_n_blocks / 4)); // between shared memory tile reads
  constexpr int a_sh_rd_delta_i = a_sh_stride * 16; // within a shared memory tile
  constexpr int a_sh_stage = a_sh_stride * (16 * thread_m_blocks); // overall size of a tile
  constexpr int a_sh_wr_iters = ceildiv(a_sh_stage, a_sh_wr_delta); // number of shared write iterations for a tile

  // B is repacked per 128-column strip: strip j owns the contiguous region [j * k * 64, (j + 1) * k * 64) bytes,
  // indexed in int4 units by new = j * (k * 4) + t * 512 + ii * 64 + o (t = 128-k tile, ii = 16-k row group inside the
  // tile, o in [0, 64)). A block therefore streams its own 256 KB sequentially instead of 1 KB chunks at an 88 KB stride.
  constexpr int b_sh_stride = 32 * thread_n_blocks / 4;
  int b_gl_rd_delta_o = b_sh_stride * thread_k_blocks; // one 128-k tile of the strip (== b_sh_stage)
  int b_gl_rd_delta_i = b_sh_stride * (threads / b_sh_stride); // == threads; the write-iteration i steps ii by that
  constexpr int b_sh_wr_delta = threads;
  constexpr int b_sh_rd_delta = threads;
  constexpr int b_sh_stage = b_sh_stride * thread_k_blocks;
  constexpr int b_sh_wr_iters = b_sh_stage / b_sh_wr_delta;

  int s_gl_stride = prob_n / 8;
  constexpr int s_sh_stride = 16 * thread_n_blocks / 8;
  constexpr int s_sh_stage = s_sh_stride;
  int s_gl_rd_delta = s_gl_stride;

  // Global A read index of current thread.
  int a_gl_rd = a_gl_stride * (threadIdx.x / a_gl_rd_delta_o) + (threadIdx.x % a_gl_rd_delta_o);
  a_gl_rd += a_gl_rd_delta_o * slice_row;
  // Shared write index of current thread.
  int a_sh_wr = a_sh_stride * (threadIdx.x / a_gl_rd_delta_o) + (threadIdx.x % a_gl_rd_delta_o);
  // Shared read index.
  int a_sh_rd = a_sh_stride * ((threadIdx.x % 32) % 16) + (threadIdx.x % 32) / 16;
  a_sh_rd += 2 * ((threadIdx.x / 32) / (thread_n_blocks / 4));

  int b_gl_rd = b_sh_stride * (threadIdx.x / b_sh_stride) + (threadIdx.x % b_sh_stride);
  b_gl_rd += slice_col * (b_sh_stride * thread_k_blocks * k_tiles); // the block's whole strip (k * 4 int4 = k * 64 B)
  b_gl_rd += b_gl_rd_delta_o * slice_row;
  int b_sh_wr = threadIdx.x;
  int b_sh_rd = threadIdx.x;

  int s_gl_rd = s_gl_stride * ((thread_k_blocks * slice_row) / group_blocks) + s_sh_stride * slice_col + threadIdx.x;
  int s_sh_wr = threadIdx.x;
  int s_sh_rd;
  // We use a different scale layout for grouped and column-wise quantization as we scale a `half2` tile in column-major
  // layout in the former and in row-major in the latter case.
  if (group_blocks != -1)
    s_sh_rd = 8 * ((threadIdx.x / 32) % (thread_n_blocks / 4)) + (threadIdx.x % 32) / 4;
  else
    s_sh_rd = 8 * ((threadIdx.x / 32) % (thread_n_blocks / 4)) + (threadIdx.x % 32) % 4;
  
  // Precompute which thread should not read memory in which iterations; this is needed if there are more threads than
  // required for a certain tilesize or when the batchsize is not a multiple of 16.
  bool a_sh_wr_pred[a_sh_wr_iters];
  #pragma unroll
  for (int i = 0; i < a_sh_wr_iters; i++)
    a_sh_wr_pred[i] = a_sh_wr_delta * i + a_sh_wr < a_sh_stride * prob_m;
  bool s_sh_wr_pred = threadIdx.x < s_sh_stride;

  // To ensure that writing and reading A tiles to/from shared memory, the latter in fragment format, is fully bank
  // conflict free, we need to use a rather fancy XOR-based layout. The key here is that neither reads nor writes of 
  // the 16-byte `int4` blocks of 8 consecutive threads involve the same shared memory banks. Further, it seems (based
  // on NSight-Compute) that each warp must also write a consecutive memory segment?
  auto transform_a = [&] (int i) {
    int row = i / a_gl_rd_delta_o;
    return a_gl_rd_delta_o * row + (i % a_gl_rd_delta_o) ^ row;
  };
  // Since the computation of this remapping is non-trivial and, due to our main loop unrolls, all shared memory 
  // accesses are static, we simply precompute both transformed reads and writes.
  int a_sh_wr_trans[a_sh_wr_iters];
  #pragma unroll
  for (int i = 0; i < a_sh_wr_iters; i++)
    a_sh_wr_trans[i] = transform_a(a_sh_wr_delta * i + a_sh_wr);
  int a_sh_rd_trans[b_sh_wr_iters][thread_m_blocks];
  #pragma unroll
  for (int i = 0; i < b_sh_wr_iters; i++) {
    #pragma unroll
    for (int j = 0; j < thread_m_blocks; j++)
      a_sh_rd_trans[i][j] = transform_a(a_sh_rd_delta_o * i + a_sh_rd_delta_i * j + a_sh_rd); 
  }

  // Since B-accesses have non-constant stride they have to be computed at runtime; we break dependicies between
  // subsequent accesses with a tile by maintining multiple pointers (we have enough registers), a tiny optimization.
  const int4* B_ptr[b_sh_wr_iters];
  #pragma unroll
  for (int i = 0; i < b_sh_wr_iters; i++)
    B_ptr[i] = B + b_gl_rd_delta_i * i + b_gl_rd;

  // ROUND 20: the m <= 16 instantiations (thread_m_blocks == 1, 4 stages) need 4 * (256 + 512 + 16) = 3136 int4 = 50,176 B,
  // which is ABOVE the 48 KB static limit, so `sh_static_int4` evaluates to 0 for them and they take the dynamic path
  // (`sh = sh_dyn`, 50,176 B passed to the attribute and the launch) without any hand-patching of this mechanism.
  // The m > 16 instantiations (66,560 / 82,944 / 99,328 B) were already dynamic. The static array still serves the
  // unreachable (1,16,4,*) entries (43,008 B).
  // `sh` stays the single pointer the rest of the kernel (including the reduction and write-out) uses.
  constexpr int sh_int4 = stages * (a_sh_stage + b_sh_stage + s_sh_stage);       // 2352 for (1,8,8,*)
  constexpr int sh_static_int4 = (sh_int4 * 16 <= 49152) ? sh_int4 : 0;          // 0 for (2/3/4,8,8,8)
  __shared__ int4 sh_static[sh_static_int4 > 0 ? sh_static_int4 : 1];
  extern __shared__ int4 sh_dyn[];
  int4* sh = (sh_static_int4 > 0) ? sh_static : sh_dyn;
  // Shared memory storage for global fetch pipelines. 
  int4* sh_a = sh;
  int4* sh_b = sh_a + (stages * a_sh_stage);
  int4* sh_s = sh_b + (stages * b_sh_stage);
  // Register storage for double buffer of shared memory reads. 
  FragA frag_a[2][thread_m_blocks];
  I4 frag_b_quant[2];
  FragC frag_c[thread_m_blocks][4][2];
  FragS frag_s[2][4];
  // Scale fragment for the whole 128-wide k tile: for every reachable instantiation the group spans a full tile
  // (g = group_blocks / thread_k_blocks == 1), so both k sub-tiles use the same scales. It must be an array of 4
  // FragS (= 16 B, one half2 per n sub-tile) because it is filled by a single 16-byte shared-memory load.
  // frag_s stays for the per-column (group_blocks == -1) write-out path.
  FragS frag_s_cur[4];

  // Zero accumulators.
  auto zero_accums = [&] () {
    #pragma unroll
    for (int i = 0; i < thread_m_blocks * 4 * 2 * 4; i++)
      reinterpret_cast<float*>(frag_c)[i] = 0;
  };

  // Issue order of the three copies inside one tile is a property of the instantiation, not of the data: the m > 16
  // kernels (thread_m_blocks > 1) put the DRAM-bound B copy first and the L2-resident A copies last, the m <= 16
  // kernels put A first. b_first is a compile-time constant, so the unused branch vanishes and each pointer advances
  // exactly once per tile; all three copies stay in the SAME commit group behind the single fence below.
  constexpr bool b_first = (thread_m_blocks > 1);

  // Asynchronously fetch the next A, B and s tile from global to the next shared memory pipeline location.
  auto fetch_to_shared = [&] (int pipe, int a_off, bool pred = true) {
    auto copy_b = [&] () {
      int4* sh_b_stage = sh_b + b_sh_stage * pipe;
      #pragma unroll
      for (int i = 0; i < b_sh_wr_iters; i++) {
        cp_async4_stream(&sh_b_stage[b_sh_wr_delta * i + b_sh_wr], B_ptr[i]);
        B_ptr[i] += b_gl_rd_delta_o;
      }
    };
    // Only fetch scales if this tile starts a new group
    auto copy_s = [&] () {
      if (group_blocks != -1 && pipe % (group_blocks / thread_k_blocks) == 0) {
        int4* sh_s_stage = sh_s + s_sh_stage * pipe;
        if (s_sh_wr_pred)
          cp_async4_stream(&sh_s_stage[s_sh_wr], &s[s_gl_rd]);
        s_gl_rd += s_gl_rd_delta;
      }
    };
    auto copy_a = [&] () {
      int4* sh_a_stage = sh_a + a_sh_stage * pipe;
      #pragma unroll
      for (int i = 0; i < a_sh_wr_iters; i++) {
        cp_async4_pred(
          &sh_a_stage[a_sh_wr_trans[i]],
          &A[a_gl_rd_delta_i * i + a_gl_rd + a_gl_rd_delta_o * a_off],
          a_sh_wr_pred[i]
        );
      }
    };
    if (pred) {
      if (b_first) { copy_b(); copy_s(); copy_a(); }  // round 9 order: B (DRAM) first, A (L2) last
      else         { copy_a(); copy_b(); copy_s(); }  // round 7 order: A first, B then scales
    }
    // Insert a fence even when we are winding down the pipeline to ensure that waiting is also correct at this point.
    cp_async_fence();
  };

  // Wait until the next thread tile has been loaded to shared memory.
  auto wait_for_stage = [&] () {
    // We only have `stages - 2` active fetches since we are double buffering and can only issue the next fetch when
    // it is guaranteed that the previous shared memory load is fully complete (as it may otherwise be overwritten).
    cp_async_wait<stages - 2>();
    __syncthreads();
  };

  // Load the next sub-tile from the current location in the shared memory pipe into the current register buffer.
  auto fetch_to_registers = [&] (int k, int pipe) {
    // Load the group scales ONCE per pipe instead of once per k sub-tile: with g = group_blocks / thread_k_blocks == 1
    // both sub-tiles of a 128-wide k tile use the same group, so `frag_s_cur` is loaded by the first call of a pipe
    // body (the odd sub-tile index, k == 1, which still runs after the wait_for_stage() of that pipe) and is read by
    // both matmul calls; the next store to it happens in the next pipe body, after both matmuls of this one.
    if (group_blocks != -1 && k % 2 == 1) {
      int4* sh_s_stage = sh_s + s_sh_stage * ((group_blocks / thread_k_blocks) * (pipe / (group_blocks / thread_k_blocks)));
      reinterpret_cast<int4*>(frag_s_cur)[0] = sh_s_stage[s_sh_rd];
    }
    int4* sh_a_stage = sh_a + a_sh_stage * pipe;
    #pragma unroll
    for (int i = 0; i < thread_m_blocks; i++)
      ldsm4(frag_a[k % 2][i], &sh_a_stage[a_sh_rd_trans[k % b_sh_wr_iters][i]]);
    int4* sh_b_stage = sh_b + b_sh_stage * pipe;
    frag_b_quant[k % 2] = *reinterpret_cast<I4*>(&sh_b_stage[b_sh_rd_delta * (k % b_sh_wr_iters) + b_sh_rd]);
  };

  // Execute the actual tensor core matmul of a sub-tile. 
  auto matmul = [&] (int k) {
    // We have the m dimension as the inner loop in order to encourage overlapping dequantization and matmul operations.
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      int b_quant = frag_b_quant[k % 2][j];
      int b_quant_shift = b_quant >> 8;
      FragB frag_b0 = dequant(b_quant);
      // If there are no groups, we can just scale the final output once and can avoid doing so for each weight.
      if (group_blocks != -1)
        scale(frag_b0, frag_s_cur[j], 0);
      FragB frag_b1 = dequant(b_quant_shift);
      if (group_blocks != -1)
        scale(frag_b1, frag_s_cur[j], 1);
      #pragma unroll
      for (int i = 0; i < thread_m_blocks; i++) {
        mma(frag_a[k % 2][i], frag_b0, frag_c[i][j][0]);
        mma(frag_a[k % 2][i], frag_b1, frag_c[i][j][1]);
      }
    }
  };

  // Since we slice across the k dimension of a tile in order to increase the number of warps while keeping the n
  // dimension of a tile reasonable, we have multiple warps that accumulate their partial sums of the same output
  // location; which we have to reduce over in the end. We do in shared memory.
  auto thread_block_reduce = [&] () {
    constexpr int red_off = threads / b_sh_stride / 2;
    if (red_off >= 1) {
      int red_idx = threadIdx.x / b_sh_stride;
      constexpr int red_sh_stride = b_sh_stride * 4 * 2;
      constexpr int red_sh_delta = b_sh_stride; 
      int red_sh_rd = red_sh_stride * (threadIdx.x / b_sh_stride) + (threadIdx.x % b_sh_stride);

      // Parallel logarithmic shared memory reduction. We make sure to avoid any unnecessary read or write iterations,
      // e.g., for two warps we write only once by warp 1 and read only once by warp 0. 

      #pragma unroll
      for (int m_block = 0; m_block < thread_m_blocks; m_block++) {
        #pragma unroll
        for (int i = red_off; i > 0; i /= 2) {
          if (i <= red_idx && red_idx < 2 * i) {
            #pragma unroll
            for (int j = 0; j < 4 * 2; j++) {
              int red_sh_wr = red_sh_delta * j + (red_sh_rd - red_sh_stride * i);
              if (i < red_off) {
                float* c_rd = reinterpret_cast<float*>(&sh[red_sh_delta * j + red_sh_rd]);
                float* c_wr = reinterpret_cast<float*>(&sh[red_sh_wr]);
                #pragma unroll
                for (int k = 0; k < 4; k++)
                  reinterpret_cast<FragC*>(frag_c)[4 * 2 * m_block + j][k] += c_rd[k] + c_wr[k];
              }
              sh[red_sh_wr] = reinterpret_cast<int4*>(&frag_c)[4 * 2 * m_block + j];
            }
          }
          __syncthreads();
        }
        if (red_idx == 0) {
          #pragma unroll
          for (int i = 0; i < 4 * 2; i++) {
            float* c_rd = reinterpret_cast<float*>(&sh[red_sh_delta * i + red_sh_rd]);
            #pragma unroll
            for (int j = 0; j < 4; j++)
              reinterpret_cast<FragC*>(frag_c)[4 * 2 * m_block + i][j] += c_rd[j];
          }
        }
        __syncthreads();
      }
    }
  };

  // Since multiple threadblocks may process parts of the same column slice, we finally have to globally reduce over
  // the results. As the striped partioning minimizes the number of such reductions and our outputs are usually rather
  // small, we perform this reduction serially in L2 cache.
  auto global_reduce = [&] (bool first = false, bool last = false) {
    // We are very careful here to reduce directly in the output buffer to maximize L2 cache utilization in this step. 
    // To do this, we write out results in FP16 (but still reduce with FP32 compute).
    constexpr int active_threads = 32 * thread_n_blocks / 4;
    if (threadIdx.x < active_threads) {
      int c_gl_stride = prob_n / 8;
      int c_gl_wr_delta_o = 8 * c_gl_stride;
      int c_gl_wr_delta_i = 4 * (active_threads / 32);
      int c_gl_wr = c_gl_stride * ((threadIdx.x % 32) / 4) + 4 * (threadIdx.x / 32) + threadIdx.x % 4;
      c_gl_wr += (2 * thread_n_blocks) * slice_col;
      constexpr int c_sh_wr_delta = active_threads;
      int c_sh_wr = threadIdx.x;

      int row = (threadIdx.x % 32) / 4;

      if (!first) {
        // Interestingly, doing direct global accesses here really seems to mess up the compiler and lead to slowdowns,
        // hence we also use async-copies even though these fetches are not actually asynchronous.
        #pragma unroll
        for (int i = 0; i < thread_m_blocks * 4; i++) {
          cp_async4_pred(
            &sh[c_sh_wr + c_sh_wr_delta * i],
            &C[c_gl_wr + c_gl_wr_delta_o * (i / 2) + c_gl_wr_delta_i * (i % 2)],
            i < (thread_m_blocks - 1) * 4 || 8 * (i / 2) + row < prob_m
          );
        }
        cp_async_fence();
        cp_async_wait<0>();
      }

      #pragma unroll
      for (int i = 0; i < thread_m_blocks * 4; i++) {
        if (i < (thread_m_blocks - 1) * 4 || 8 * (i / 2) + row < prob_m) {
          if (!first) {
            int4 c_red = sh[c_sh_wr + i * c_sh_wr_delta];
            #pragma unroll
            for (int j = 0; j < 2 * 4; j++) {
              reinterpret_cast<float*>(&frag_c)[4 * 2 * 4 * (i / 4) + 4 * j + (i % 4)] += __half2float(
                reinterpret_cast<__half*>(&c_red)[j]
              );
            }
          }
          if (!last) {
            int4 c;
            #pragma unroll
            for (int j = 0; j < 2 * 4; j++) {
              reinterpret_cast<__half*>(&c)[j] = __float2half(
                reinterpret_cast<float*>(&frag_c)[4 * 2 * 4 * (i / 4) + 4 * j + (i % 4)]
              );
            }
            C[c_gl_wr + c_gl_wr_delta_o * (i / 2) + c_gl_wr_delta_i * (i % 2)] = c;
          }
        }
      }
    }
  };

  // Write out the reduce final result in the correct layout. We only actually reshuffle matrix fragments in this step,
  // the reduction above is performed in fragment layout. 
  auto write_result = [&] () {
    int c_gl_stride = prob_n / 8;
    constexpr int c_sh_stride = 2 * thread_n_blocks + 1;
    int c_gl_wr_delta = c_gl_stride * (threads / (2 * thread_n_blocks));
    constexpr int c_sh_rd_delta = c_sh_stride * (threads / (2 * thread_n_blocks));

    int c_gl_wr = c_gl_stride * (threadIdx.x / (2 * thread_n_blocks)) + (threadIdx.x % (2 * thread_n_blocks));
    c_gl_wr += (2 * thread_n_blocks) * slice_col;
    int c_sh_wr = (4 * c_sh_stride) * ((threadIdx.x % 32) / 4) + (threadIdx.x % 32) % 4;
    c_sh_wr += 32 * (threadIdx.x / 32);
    int c_sh_rd = c_sh_stride * (threadIdx.x / (2 * thread_n_blocks)) + (threadIdx.x % (2 * thread_n_blocks));

    int c_gl_wr_end = c_gl_stride * prob_m;

    // We first reorder in shared memory to guarantee the most efficient final global write patterns
    auto write = [&] (int idx, float c0, float c1, FragS& s) {
      half2 res = __halves2half2(__float2half(c0), __float2half(c1));
      if (group_blocks == -1) // for per-column quantization we finally apply the scale here
        res = __hmul2(res, s[0]);
      ((half2*) sh)[idx] = res;
    };
    if (threadIdx.x / 32 < thread_n_blocks / 4) {
      #pragma unroll
      for (int i = 0; i < thread_m_blocks; i++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {
          int wr = c_sh_wr + 8 * j;
          write(wr + (4 * c_sh_stride) * 0 + 0, frag_c[i][j][0][0], frag_c[i][j][0][1], frag_s[j / 2][2 * (j % 2) + 0]);
          write(wr + (4 * c_sh_stride) * 8 + 0, frag_c[i][j][0][2], frag_c[i][j][0][3], frag_s[j / 2][2 * (j % 2) + 0]);
          write(wr + (4 * c_sh_stride) * 0 + 4, frag_c[i][j][1][0], frag_c[i][j][1][1], frag_s[j / 2][2 * (j % 2) + 1]);
          write(wr + (4 * c_sh_stride) * 8 + 4, frag_c[i][j][1][2], frag_c[i][j][1][3], frag_s[j / 2][2 * (j % 2) + 1]);
        }
        c_sh_wr += 16 * (4 * c_sh_stride);
      }
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < ceildiv(16 * thread_m_blocks, threads / (2 * thread_n_blocks)); i++) {
      if (c_gl_wr < c_gl_wr_end) {
        C[c_gl_wr] = sh[c_sh_rd];
        c_gl_wr += c_gl_wr_delta;
        c_sh_rd += c_sh_rd_delta;
      }
    }
  };

  // Start global fetch and register load pipelines. 
  auto start_pipes = [&] () {
    #pragma unroll
    for (int i = 0; i < stages - 1; i++)
      fetch_to_shared(i, i, i < slice_iters);
    zero_accums();
    wait_for_stage();
    fetch_to_registers(0, 0);
    a_gl_rd += a_gl_rd_delta_o * (stages - 1);
  };
  start_pipes();

  // Main loop.
  while (slice_iters) {
    // We unroll over both the global fetch and the register load pipeline to ensure all shared memory accesses are
    // static. Note that both pipelines have even length meaning that the next iteration will always start at index 0.
    #pragma unroll
    for (int pipe = 0; pipe < stages;) {
      #pragma unroll
      for (int k = 0; k < b_sh_wr_iters; k++) {
        fetch_to_registers(k + 1, pipe % stages);
        if (k == b_sh_wr_iters - 2) {
          // PATCH (expert_reference): when one scale group spans several k-tiles (thread_k = 64), the scale stage
          // about to be refilled may still be read by other warps for the current tile; wait for them first.
          if (group_blocks != -1 && group_blocks / thread_k_blocks > 1)
            __syncthreads();
          fetch_to_shared((pipe + stages - 1) % stages, pipe, slice_iters >= stages);
          pipe++;
          wait_for_stage();
        }
        matmul(k);
      }
      slice_iters--;
      if (slice_iters == 0)
        break;
    }
    a_gl_rd += a_gl_rd_delta_o * stages;

    // Process results and, if necessary, proceed to the next column slice. While this pattern may not be the most
    // readable, other ways of writing the loop seemed to noticeably worse performance after compliation.
    if (slice_iters == 0) {
      cp_async_wait<0>();
      bool last = slice_idx == slice_count - 1;
      // For per-column scales, we only fetch them here in the final step before write-out
      if (group_blocks == -1 && last) {
        if (s_sh_wr_pred)
          cp_async4_stream(&sh_s[s_sh_wr], &s[s_gl_rd]);
        cp_async_fence();
      }
      thread_block_reduce();
      if (group_blocks == -1 && last) {
        cp_async_wait<0>();
        __syncthreads();
        if (threadIdx.x / 32 < thread_n_blocks / 4) {
          reinterpret_cast<int4*>(&frag_s)[0] = sh_s[s_sh_rd + 0];
          reinterpret_cast<int4*>(&frag_s)[1] = sh_s[s_sh_rd + 4];
        }
      }
      if (slice_count > 1) { // only globally reduce if there is more than one block in a slice
        barrier_acquire(&locks[slice_col], slice_idx);
        global_reduce(slice_idx == 0, last);
        barrier_release(&locks[slice_col], last);
      }
      if (last) // only the last block in a slice actually writes the result
        write_result();
      slice_row = 0;
      slice_col_par++;
      slice_col++;
      init_slice();
      if (slice_iters) {
        a_gl_rd = a_gl_stride * (threadIdx.x / a_gl_rd_delta_o) + (threadIdx.x % a_gl_rd_delta_o);
        // B is never advanced by init_slice, so recompute the per-slice base instead of bumping the pointers.
        #pragma unroll
        for (int i = 0; i < b_sh_wr_iters; i++)
          B_ptr[i] = B + b_gl_rd_delta_i * i + b_sh_stride * (threadIdx.x / b_sh_stride)
                       + (threadIdx.x % b_sh_stride) + slice_col * (b_sh_stage * k_tiles);
        s_gl_rd = s_sh_stride * slice_col + threadIdx.x;
        start_pipes();
      }
    }
  }
}


// 8 warps are a good choice since every SM has 4 schedulers and having more than 1 warp per schedule allows some more
// latency hiding. At the same time, we want relatively few warps to have many registers per warp and small tiles.
const int THREADS = 256;
const int STAGES = 4; // 4 pipeline stages fit into shared memory
// The (1, 8, 8) shape used for m <= 16 needs 12544 B per stage (A 4096 + B 8192 + S 256). ROUND 20: 4 stages, i.e.
// 50176 B, which is 1024 B above the 48 KB static limit -> these two instantiations now use DYNAMIC shared memory and
// need the opt-in. 50176 B and the previous 37632 B round up to the SAME 64 KB step of the carveout ladder, so the
// L1/shared partition and the 1 block/SM occupancy are unchanged: this is a clean A/B on prefetch depth. 4 stages keeps
// stages - 2 = 2 cp.async groups (2 * 8192 = 16 KB of B) in flight, exactly like the m > 16 pipeline (was 1 group).
const int STAGES_SMALL = 4;
// The m > 16 shapes use thread_k = 128 / thread_n = 128: one stage is a_sh_stage 1024 + b_sh_stage 512 + s_sh_stage 16
// = 1552 int4 = 24832 B, so 4 stages = 99328 B, just under the 101376 B opt-in cap (and 99328 + 1024 driver <= 102400
// per SM), i.e. the pipeline depth is kept while the barrier count is halved.
const int STAGES_K128 = 4;
const int SHARED_MEM = 96 * 1024; // max shared memory on compute capability 8.6 (< 8.0)

// Exact dynamic shared memory of one instantiation (same layout as the kernel: stages * (a + b + s) tiles of int4).
template <int TM, int TN, int TK, int ST>
constexpr int smem_bytes() {
  return ST * ((16 * TK / 8) * (16 * TM) + (32 * TN / 4) * TK + 16 * TN / 8) * 16;
}
// The m <= 16 instantiation now needs 4 * 12,544 B = 50,176 B, which no longer fits the 48 KB static-array limit, so it
// takes the dynamic path: 50,176 B must be passed to BOTH cudaFuncSetAttribute and the <<<...>>> launch. set_smem_attr's
// `bytes == 0` early return therefore must not fire for these two entries (it does not: 50,176 != 0).
constexpr int SMEM_SMALL = smem_bytes<1, 8, 8, STAGES_SMALL>(); // 50176 B for STAGES_SMALL == 4
constexpr int SMEM_K128_M2 = smem_bytes<2, 8, 8, STAGES_K128>();
constexpr int SMEM_K128_M3 = smem_bytes<3, 8, 8, STAGES_K128>();
constexpr int SMEM_K128_M4 = smem_bytes<4, 8, 8, STAGES_K128>();

// Set the max dynamic shared memory attribute once per kernel instantiation. It depends only on the compile-time
// configuration, so it is hoisted out of the timed path instead of running before every launch.
template <int TM, int TN, int TK, int ST, int GB>
inline void set_smem_attr(int bytes) {
  // bytes == 0 means the instantiation uses STATIC shared memory only: nothing to opt in to.
  if (bytes == 0)
    return;
  static bool done = false;
  if (!done) {
    cudaFuncSetAttribute(
      w4a16_gemm_kernel<THREADS, TM, TN, TK, ST, GB>,
      cudaFuncAttributeMaxDynamicSharedMemorySize,
      bytes
    );
    done = true;
  }
}

// Pin the preferred L1/shared carveout per instantiation (a per-instantiation constant, set once in prepare_w4a16_weights
// before any launch, so the timed path issues no attribute call and no data crosses between calls).
template <int TM, int TN, int TK, int ST, int GB>
inline void set_carveout(int pct) {
  cudaFuncSetAttribute(
    w4a16_gemm_kernel<THREADS, TM, TN, TK, ST, GB>,
    cudaFuncAttributePreferredSharedMemoryCarveout,
    pct
  );
}

// SMEMB = dynamic shared memory requested from cudaFuncSetAttribute (0 => static-smem kernel, no opt-in);
// SMEMB_STATIC = dynamic shared memory passed to the launch (0 => the kernel uses its static array instead).
#define CALL_IF(THREAD_M_BLOCKS, THREAD_N_BLOCKS, THREAD_K_BLOCKS, GROUP_BLOCKS, NSTAGES, SMEMB, SMEMB_STATIC) \
  else if ( \
    thread_m_blocks == THREAD_M_BLOCKS && thread_n_blocks == THREAD_N_BLOCKS && thread_k_blocks == THREAD_K_BLOCKS && \
    group_blocks == GROUP_BLOCKS \
  ) { \
    set_smem_attr<THREAD_M_BLOCKS, THREAD_N_BLOCKS, THREAD_K_BLOCKS, NSTAGES, GROUP_BLOCKS>(SMEMB); \
    w4a16_gemm_kernel< \
      THREADS, THREAD_M_BLOCKS, THREAD_N_BLOCKS, THREAD_K_BLOCKS, NSTAGES, GROUP_BLOCKS \
    ><<<blocks, THREADS, SMEMB_STATIC, stream>>>( \
      A_ptr, B_ptr, C_ptr, s_ptr, \
      prob_m, prob_n, prob_k, \
      locks \
    ); \
  }

const int ERR_PROB_SHAPE = 1;
const int ERR_KERN_SHAPE = 2;

int marlin_cuda(
  const void* A,
  const void* B,
        void* C,
        void* s,
  int prob_m,
  int prob_n,
  int prob_k,
  void* workspace,
  int groupsize = -1,
  int dev = 0,
  cudaStream_t stream = 0,
  int thread_k = -1,
  int thread_n = -1,
  int sms = -1,
  int max_par = 16
) {
  int tot_m = prob_m;
  int tot_m_blocks = ceildiv(tot_m, 16);
  int pad = 16 * tot_m_blocks - tot_m;

  if (sms == -1)
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  if (thread_k == -1 || thread_n == -1) {
    if (prob_m <= 16) {
      // For small batchizes, better partioning is slightly more important than better compute utilization
      thread_k = 128;
      thread_n = 128;
    } else {
      // thread_k = 128 gives group_blocks / thread_k_blocks == 1, so the group-split patch barrier compiles out and a
      // block executes exactly ONE barrier per 128-wide k tile; thread_n = 128 halves the k-split, which halves the
      // depth of the serialized shared-memory reduce and of the cross-block slice chain. The smaller tile keeps the
      // per-stage shared memory at 24832 B, so four stages still fit.
      thread_k = 128;
      thread_n = 128;
    }
  }

  int thread_k_blocks = thread_k / 16;
  int thread_n_blocks = thread_n / 16;
  int group_blocks = (groupsize == -1) ? -1 : groupsize / 16;

  if (prob_n % thread_n != 0 || prob_k % thread_k != 0 || (group_blocks != -1 && prob_k % group_blocks != 0))
    return ERR_PROB_SHAPE;
  if (prob_m == 0 || prob_n == 0 || prob_k == 0)
    return 0;

  // Size the grid by the number of 128-column strips of B instead of by the SM count, for EVERY batchsize. Then
  // blocks == prob_n / thread_n, iters == k_tiles, so every block gets slice_row = 0, slice_col_par = blockIdx.x and
  // slice_count = 1: no cross-block exchange at all (no locks, fences, spin, global_reduce, no FP16 C round trip
  // through L2) and no idle block, for the m > 16 shapes as well as the small ones.
  int n_strips = prob_n / thread_n;
  int blocks = n_strips < sms ? n_strips : sms;
  if (blocks < 1)
    blocks = 1;

  const int4* A_ptr = (const int4*) A;
  const int4* B_ptr = (const int4*) B;
  int4* C_ptr = (int4*) C;
  const int4* s_ptr = (const int4*) s;

  int cols = prob_n / thread_n;
  int* locks = (int*) workspace;

  int ret = 0;
  for (int i = 0; i < tot_m_blocks; i += 4) {
    int thread_m_blocks = tot_m_blocks - i;
    prob_m = tot_m - 16 * i;
    int par = 1;
    if (thread_m_blocks > 4) {
      // Note that parallel > 1 currently only works for inputs without any padding
      par = (16 * thread_m_blocks - pad) / 64;
      if (par > max_par)
        par = max_par;
      prob_m = 64 * par;
      i += 4 * (par - 1);
      thread_m_blocks = 4;
    }
    
    // For compilation speed, we only define the kernel configurations that have seemed useful (in terms of performance)
    // in our testing, however many more are, in principle, possible.
    if (false) {}
    CALL_IF(1,  8,  8, -1, STAGES_SMALL, SMEM_SMALL, SMEM_SMALL) // 50176 B: dynamic, opt-in + carveout 67
    CALL_IF(1,  8,  8,  8, STAGES_SMALL, SMEM_SMALL, SMEM_SMALL) // 50176 B: dynamic, opt-in + carveout 67
    CALL_IF(2,  8,  8,  8, STAGES_K128, SMEM_K128_M2, SMEM_K128_M2)
    CALL_IF(3,  8,  8,  8, STAGES_K128, SMEM_K128_M3, SMEM_K128_M3)
    CALL_IF(4,  8,  8,  8, STAGES_K128, SMEM_K128_M4, SMEM_K128_M4)
    // Old thread_k = 64 / thread_n = 256 configurations; unreachable now but kept so the list stays complete.
    // (1,16,4,*) needs only 43,008 B, i.e. it also fits the static array, so it must not request any dynamic smem (0/0,
    // NOT SMEM_SMALL: that constant now belongs to the 4-stage (1,8,8,*) instantiations).
    CALL_IF(1, 16,  4, -1, STAGES, 0, 0)
    CALL_IF(1, 16,  4,  8, STAGES, 0, 0)
    CALL_IF(2, 16,  4, -1, STAGES, SHARED_MEM, SHARED_MEM)
    CALL_IF(2, 16,  4,  8, STAGES, SHARED_MEM, SHARED_MEM)
    CALL_IF(3, 16,  4, -1, STAGES, SHARED_MEM, SHARED_MEM)
    CALL_IF(3, 16,  4,  8, STAGES, SHARED_MEM, SHARED_MEM)
    CALL_IF(4, 16,  4, -1, STAGES, SHARED_MEM, SHARED_MEM)
    CALL_IF(4, 16,  4,  8, STAGES, SHARED_MEM, SHARED_MEM)
    else
      ret = ERR_KERN_SHAPE;

    A_ptr += 16 * thread_m_blocks * (prob_k / 8) * par;
    C_ptr += 16 * thread_m_blocks * (prob_n / 8) * par;
  }

  return ret;
}


#endif

// ---- benchmark interface ----

constexpr int W4_GROUP = 128;

namespace marlin_ref {
inline void ok(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
// Port of marlin/__init__.py::_get_perms().
inline void perms(std::vector<int>& perm, std::vector<int>& scale_perm) {
    perm.clear();
    for (int i = 0; i < 32; ++i) {
        std::vector<int> perm1;
        const int col = i / 4;
        for (int block = 0; block < 2; ++block) {
            const int rows[4] = {2 * (i % 4), 2 * (i % 4) + 1, 2 * (i % 4 + 4), 2 * (i % 4 + 4) + 1};
            for (int row : rows) perm1.push_back(16 * row + col + 8 * block);
        }
        for (int j = 0; j < 4; ++j)
            for (int p : perm1) perm.push_back(p + 256 * j);
    }
    const int interleave[8] = {0, 2, 4, 6, 1, 3, 5, 7};
    std::vector<int> mixed(perm.size());
    for (std::size_t r = 0; r < perm.size() / 8; ++r)
        for (int c = 0; c < 8; ++c) mixed[r * 8 + c] = perm[r * 8 + interleave[c]];
    perm = mixed;
    scale_perm.clear();
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j) scale_perm.push_back(i + 8 * j);
}
inline int env_int(const char* name, int fallback) { const char* v = std::getenv(name); return v ? std::atoi(v) : fallback; }
inline void*& workspace() { static void* ptr = nullptr; return ptr; }
}  // namespace marlin_ref

// Port of marlin/__init__.py::Layer.pack() for groupsize 128, starting from already quantized values.
inline void prepare_w4a16_weights(const unsigned int* qweight, const __half* scales, unsigned int* packed_w,
                                  __half* packed_s, int n, int k, cudaStream_t stream) {
    using namespace marlin_ref;
    // Pin the preferred L1/shared carveout once per instantiation, outside the timed path: 67% is the smallest setting on
    // the 100 KB ladder (64 KB step) that covers the 50,176 B dynamic pipeline of the m <= 16 kernels, the same step that
    // already covered their previous 37,632 B, so the L1/shared partition is unchanged by the 3 -> 4 stage change; the
    // m > 16 kernel needs the full carveout for its 99,328 B dynamic pipeline. Per-instantiation constants only, so
    // nothing computed from x carries over between calls.
    set_carveout<1, 8, 8, STAGES_SMALL, -1>(67);
    set_carveout<1, 8, 8, STAGES_SMALL,  8>(67);
    set_carveout<4, 8, 8, STAGES_K128,   8>(100);
    const std::size_t nw = std::size_t(n) * (k / 8), ns = std::size_t(n) * (k / W4_GROUP);
    std::vector<unsigned int> q(nw);
    std::vector<__half> s(ns);
    ok(cudaMemcpy(q.data(), qweight, nw * 4, cudaMemcpyDeviceToHost));
    ok(cudaMemcpy(s.data(), scales, ns * 2, cudaMemcpyDeviceToHost));
    std::vector<int> perm, scale_perm;
    perms(perm, scale_perm);
    // w[kk][col]: the (k, n) matrix of 4-bit values (0..15) that Layer.pack builds before shuffling.
    auto w = [&](int kk, int col) { return int((q[std::size_t(col) * (k / 8) + kk / 8] >> (4 * (kk % 8))) & 15u); };
    // res = w.reshape(k/16, 16, n/16, 16).permute(0, 2, 1, 3).reshape(k/16, n*16), then chunks of 1024 permuted.
    const std::size_t width = std::size_t(n) * 16, total = std::size_t(k / 16) * width;
    std::vector<uint8_t> res(total), shuffled(total);
    for (int kt = 0; kt < k / 16; ++kt)
        for (int nt = 0; nt < n / 16; ++nt)
            for (int r = 0; r < 16; ++r)
                for (int c = 0; c < 16; ++c)
                    res[std::size_t(kt) * width + std::size_t(nt) * 256 + r * 16 + c] = uint8_t(w(kt * 16 + r, nt * 16 + c));
    for (std::size_t chunk = 0; chunk < total / perm.size(); ++chunk)
        for (std::size_t t = 0; t < perm.size(); ++t)
            shuffled[chunk * perm.size() + t] = res[chunk * perm.size() + perm[t]];
    std::vector<unsigned int> out(total / 8, 0u);
    for (std::size_t j = 0; j < out.size(); ++j)
        for (int i = 0; i < 8; ++i) out[j] |= unsigned(shuffled[8 * j + i]) << (4 * i);
    // Scales: (groups, n) row-major, chunks of 64 permuted by scale_perm.
    std::vector<__half> st(ns), sp(ns);
    const int groups = k / W4_GROUP;
    for (int g = 0; g < groups; ++g)
        for (int col = 0; col < n; ++col) st[std::size_t(g) * n + col] = s[std::size_t(col) * groups + g];
    for (std::size_t chunk = 0; chunk < ns / 64; ++chunk)
        for (int t = 0; t < 64; ++t) sp[chunk * 64 + t] = st[chunk * 64 + scale_perm[t]];
    // Per-block-contiguous B repack: strip j (128 columns) becomes one contiguous run of k * 64 bytes, holding its
    // 128-k tiles in order and the 8 row-groups of each tile in order, so block j streams packed_w sequentially.
    // new = j * (rg * 64) + (r / 8) * 512 + (r % 8) * 64 + o   (int4 units, rg = k / 16, o in [0, 64))
    {
        const int rg = k / 16, nblk = n / 128;
        const std::size_t strip = std::size_t(rg) * 64; // == k * 4 int4 == k * 64 bytes
        std::vector<unsigned int> out2(nw);
        const int4* src4 = reinterpret_cast<const int4*>(out.data());
        int4* dst4 = reinterpret_cast<int4*>(out2.data());
        for (int j = 0; j < nblk; ++j)
            for (int r = 0; r < rg; ++r)
                std::memcpy(dst4 + std::size_t(j) * strip + (r / 8) * 512 + (r % 8) * 64,
                            src4 + std::size_t(r) * (n / 2) + std::size_t(j) * 64,
                            64 * sizeof(int4)); // 1024 B = 128 columns x 16 k
        ok(cudaMemcpy(packed_w, out2.data(), nw * 4, cudaMemcpyHostToDevice));
    }
    ok(cudaMemcpy(packed_s, sp.data(), ns * 2, cudaMemcpyHostToDevice));
    // Zeroed lock workspace, at least n / 128 * max_par ints; Marlin leaves it zeroed after each call.
    if (!workspace()) {
        ok(cudaMalloc(&workspace(), std::size_t(n / 128) * 16 * sizeof(int)));
        ok(cudaMemset(workspace(), 0, std::size_t(n / 128) * 16 * sizeof(int)));
    }
    (void)stream;
}

inline void launch_w4a16_gemm(const __half* x, const unsigned int* packed_w, const __half* packed_s, __half* y, int m,
                              int n, int k, cudaStream_t stream) {
    int dev = 0;
    marlin_ref::ok(cudaGetDevice(&dev));
    const int err = marlin_cuda(x, packed_w, y, const_cast<__half*>(packed_s), m, n, k, marlin_ref::workspace(),
                                W4_GROUP, dev, stream, marlin_ref::env_int("MARLIN_TK", -1), marlin_ref::env_int("MARLIN_TN", -1), marlin_ref::env_int("MARLIN_SMS", -1), 16);
    if (err) throw std::runtime_error("marlin_cuda failed with code " + std::to_string(err));
}
