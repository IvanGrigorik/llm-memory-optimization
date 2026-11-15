// Pipelined FP16xFP16->FP32 tensor-core GEMM. Only this file changes.
// Fast path: 96x256x64 block tile, 2-stage cp.async pipeline (only 64 barriers
// per block instead of 128), padded conflict-free strides, 8 warps of 48x64
// warp tiles from raw mma.sync.m16n8k16 + ldmatrix with a rolling 2-buffer
// fragment prefetch across the 4 k-substeps.
// Generic path (K or N not a multiple of 8): scalar-load WMMA fallback tile.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdint>
#include <cstdef>

namespace gk {
constexpr int BM = 96, BN = 256, BK = 64, STAGES = 2, THREADS = 256;
constexpr int AS_LD = BK + 8;                              // 72 halves
constexpr int BS_LD = BN + 8;                              // 264 halves
constexpr int AS_HALVES = BM * AS_LD;                      // 6912
constexpr int BS_HALVES = BK * BS_LD;                      // 16896
constexpr int STAGE_BYTES = (AS_HALVES + BS_HALVES) * 2;   // 47616
constexpr int SMEM_BYTES = STAGES * STAGE_BYTES;           // 95232
constexpr int WM = 48, WN = 64;                            // warp tile, 2x4 warps
constexpr int EPI_LD = 20;                                 // scratch row stride (floats)
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src, bool pred) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(src));
    } else {
        *reinterprete_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
    }
}
