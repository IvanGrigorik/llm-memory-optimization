BASE: round 5 (0.532 ms, kernel 533.8 us, 880.1 GB/s). It is now at the physical wall: dram__bytes_read = 469.8 MB = K*N*2 exactly, 96.6 % of peak-sustained read, dram__cycles_active = 97.14 % of elapsed, ideal sectors (14.74 M vs 14.68 M), 60 registers, all 112 blocks doing identical work. The whole remaining gap is 15.3 us of DRAM idle time (2.86 % of elapsed) plus the ramp. There is no traffic to remove and no coalescing to fix, so this round attacks the only thing left: how fast the DRAM queue fills at the start of the kernel and how deep it stays. Keep the decomposition, the epilogue, the math and the load type exactly as they are; change only the request depth.

MEASURED MOTIVATION: with 16 warps/SM and 8 x 16 B loads in flight per thread, each SM keeps 16 x 8 x 512 B = 64 KB of B requests outstanding. The kernel spends 2.86 % of elapsed cycles with DRAM idle, most of it in the ramp at block start (one wave of 112 blocks, so there is exactly one ramp) and in the drain before the epilogue. Doubling the per-warp request depth doubles the outstanding bytes to 128 KB per SM without touching occupancy, registers per SM or the epilogue.

CHANGE (single change: UNROLL 8 -> 16):
- In namespace gemm_decode: `constexpr int UNROLL = 16;` (KC = 512, so 512/16 = 32 exact iterations). Everything else stays: VEC = 8, BN = 256, NB = 112, THREADS = 512, NSLOT = 32, KGRP = 16, KC = 512.
- Prologue: prefetch `int4 v0[UNROLL]` = 16 loads before the A staging copy (unchanged pattern, just UNROLL terms):
```
  int4 v0[UNROLL];
  #pragma unroll
  for (int u = 0; u < UNROLL; ++u) v0[u] = __ldcs(reinterpret_cast<const int4*>(bp + (std::size_t)u * KSTEP));
  /* A staging: APASS = K/(THREADS*VEC) = 2 passes of int4 copies */
  __syncthreads();
  #pragma unroll
  for (int u = 0; u < UNROLL; ++u) accum8(acc, __half2float(sA[g + KGRP * u]), v0[u]);
  bp += (std::size_t)UNROLL * KSTEP;
  int ai = g + KGRP * UNROLL;
  for (int i = UNROLL; i < KC; i += UNROLL) { int4 v[UNROLL]; /* 16 __ldcs loads, then 16 accum8, then bp += UNROLL*KSTEP; ai += KGRP*UNROLL; */ }
```
- `__launch_bounds__(512)` stays without a min-blocks argument: only 112 blocks exist (one per SM), so ptxas may use up to 128 registers. UNROLL = 16 needs ~32 more registers than UNROLL = 8, so expect ~90. If ptxas reports ANY local-memory spill (`ptxas -v` "spill stores/loads"), step down to UNROLL = 8 and keep round 5's kernel rather than spilling - a spill would add DRAM traffic and lose more than the ramp is worth.

WHAT MUST NOT CHANGE (all verified good in round 5):
- `__ldcs` on every B load and `int4` as the load type: the SASS must still show exactly 16 `LDG.E.EF.128` per loop iteration, no 64-bit or 32-bit variants. Do not switch to a struct of `__half2`.
- `accum8(Acc8&, float, const int4&)` with `__half22float2` + 8 FP32 `fmaf`; A read from the single 16 KB `__shared__ __align__(16) __half sA[K]` staged once per block; no `__syncthreads()` inside the k loop.
- The in-block split-K epilogue: sA reused as 16 x 256 FP32 partials (16384 B), two `float4` stores per thread, `__syncthreads()`, then `if (threadIdx.x < BN)` sums `red[q*BN + threadIdx.x]` for q = 0..15 and writes C coalesced. KGRP is unchanged, so the epilogue code is unchanged.
- The literal kernel name `gemm_kernel` and `launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream)` launching `gemm_kernel<<<NB, THREADS, 0, stream>>>(A, B, C)`. No static or `__device__` state, no second kernel, no DRAM partials, no value-dependent branching.
- Everything divides exactly (28672 = 112*256, 8192 = 16*512, 512/16 = 32, 256 = 32*8, 512*8*2 = 8192): no tails, no masks.

PITFALLS:
- Do not change BN, NB, THREADS, NSLOT or KGRP this round: round 5 already proved the decomposition is fine and any of those changes re-opens the imbalance/contiguity trade-off that measured as a wash.
- Do not remove the prologue prefetch or add a barrier before it; the first 16 loads must be issued before the A staging copy.
- Report in your summary: registers per thread, whether ptxas spilled, the SASS count of LDG.E.EF.128 per iteration, and dram__bytes_read.pct_of_peak_sustained_elapsed + dram__cycles_active for the new kernel. If the kernel is not faster, say so plainly - the next round will then accept the DRAM wall and revert to round 5's UNROLL = 8.