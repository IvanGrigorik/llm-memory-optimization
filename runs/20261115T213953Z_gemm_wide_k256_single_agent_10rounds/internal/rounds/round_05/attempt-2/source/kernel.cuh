// FP16xFP16->FP32 GEMM, fixed 32768x32768x256.
// v5b: round-1 structure (128x128 tile, 256 threads, 8 warps, 2 blocks/SM, 2-stage cp.async),
// plus 128-bit stores: each warp stages a 16x32 float chunk in its own shared tile (reusing the
// dead A/B shared arrays) so every C line is written by one fully coalesced 512 B
// st.global.cs.v4 request instead of four 32 B sector stores.
#pragma once_check_placeholder
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>

namespace gk {
constexpr int M = 32768, N = 32768, K = 256;
constexpr int BM = 128, BN = 128, BK = 32;
constexpr int THREADS = 256;
constexpr int PAD = 8;
constexpr int LDA = BK + PAD;          // 40 halves = 80 B
constexpr int LDB = BN + PAD;          // 136 halves = 272 B
constexpr int STAGES = 2;
constexpr int KITER = K / BK;          // 8
constexpr int WM = 64, WN = 32;
constexpr int MF = WM / 16;            // 4
constexpr int NF = WN / 8;             // 4
constexpr int KSTEP = BK / 16;         // 2
constexpr int STG_LD = 36;             // staging stride in floats (16 B aligned)
}  // namespace gk

__device__ __forceinline__ unsigned smem_addr(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(unsigned dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;"); }
templ< int NG>
__device__ __forceinline__ void cp_waited() { asm volatile("cp.async.wait_group %0;" ::"n"(NG)); }
