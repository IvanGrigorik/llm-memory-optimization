BASE: round 10 (0.5305 ms) - still the fastest measured kernel. Rounds 11-15 (0.5335, 0.5314, 1.679, 0.5310, 0.5315) all failed to beat it. FACTS ESTABLISHED - do not re-test any of them: (a) traffic is minimal and ideal: dram__bytes_read = 469.8 MB = K*N*2 exactly, L1 load sectors 1.0x ideal, B read exactly once, no reuse is possible (B is 448 MiB, L2 is 100 MB); (b) DRAM runs at 96.6-96.7 % of peak sustained read (881 GB/s of 911 GB/s) and is active 97.2 % of elapsed cycles, so at most ~14 us of refresh/ramp overhead is left; (c) in-flight depth (rounds 6, 14), warp count and occupancy (round 8), block staggering across SMs (round 12), longer contiguous DRAM runs (round 11), shared-vs-L1 A broadcast (round 7), double buffering (round 9) and full unrolling (round 15) are ALL neutral; (d) a warp load instruction must stay ONE contiguous 512 B run of ONE k row - round 13 collapsed to 30 % of peak read and 1.68 ms when the 32 lanes spanned 16 k rows.

THE ONE THING NEVER TESTED: the temporal order in which the blocks walk the k axis. Today all 112 blocks start at k = 0 and advance in lockstep, so at any instant the whole GPU is hammering a narrow band of 32 k rows (32 x 57 KB = 1.8 MB of address space) and then moves on. That gives the memory controller very few independent row/bank streams. This round spreads the blocks over the k axis while keeping every other property identical.

CHANGE (single idea: per-block k-chunk rotation):
- Start from round 10's file and keep EVERYTHING: BN = 256, NB = N/BN = 112 blocks (grid = 112), THREADS = 512, VEC = 8, NSLOT = 32 (`s = threadIdx.x % 32`), KGRP = 16 (`g = threadIdx.x / 32`), KC = K/KGRP = 512 k rows per thread, UNROLL = 16, ASTEP = KGRP*UNROLL = 256 rows per chunk, NCHUNK = K/ASTEP = 32, `__launch_bounds__(512)`, `__ldcs` + `int4` for every B load, `__ldg` + `int4` for the A vectors, `accum8(Acc8&, float, const int4&)` with `__half22float2` + 8 FP32 `fmaf`, `__stcs` C stores, the 16 KB `__shared__` reduce buffer with its single `__syncthreads()`, the literal kernel name `gemm_kernel`, single launch from `launch_gemm`.
- Only the chunk order changes: block `blockIdx.x` begins at chunk `r0 = blockIdx.x % NCHUNK` (32 divides evenly into 112 blocks, so blocks are spread over all 32 chunks) and visits the chunks cyclically:
  ```
  const int r0 = blockIdx.x & (NCHUNK - 1);            // 0..31, distinct start per block
  const __half* bp = B + (std::size_t)(UNROLL * g) * N + (n0 + s * VEC);
  for (int j = 0; j < NCHUNK; ++j) {                   // 32 iterations
      const int cj   = (j + r0) & (NCHUNK - 1);        // rotated chunk index
      const int arow = ASTEP * cj + UNROLL * g;        // 16 consecutive rows -> 32 B of A
      const int4 av0 = __ldg(reinterpret_cast<const int4*>(A + arow));
      const int4 av1 = __ldg(reinterpret_cast<const int4*>(A + arow + 8));
      int4 v[UNROLL];
      #pragma unroll
      for (int u = 0; u < UNROLL; ++u)
          v[u] = __ldcs(reinterpret_cast<const int4*>(bp + (std::size_t)(ASTEP * cj + u) * N));
      #pragma unroll
      for (int u = 0; u < UNROLL; ++u) accum8(acc, a_of(av0, av1, u), v[u]);
  }
  ```
  Each thread still accumulates the SAME set of k rows (its group's 512 rows), only in a rotated order, and the FP32 accumulation order within a thread is unchanged (sums are over disjoint per-thread ranges, so results are bit-identical to round 10 - do not reorder the u-loop).
- If per-iteration index arithmetic costs registers, keep `bp` fixed and use the compile-time offset `ASTEP * cj + u` as written (cj is loop-variant, so one IMAD per iteration is fine).

WHY IT COULD WIN: 112 blocks spread over 32 different chunk positions means ~32 independent row streams instead of ~1, which is exactly what lets the DRAM controller keep more banks busy during refresh and turnaround windows - the only idle time that is left. If DRAM idle is pure refresh, this will be neutral, which is also a clean answer.

PITFALLS:
- Correctness must be bit-identical to round 10: do NOT change which k rows a thread owns, do NOT reorder the inner u-loop, do NOT change the epilogue.
- Do NOT change BN, NB, THREADS, NSLOT, KGRP, VEC, the grid or the load types, and do NOT reorder lanes: a warp load must remain one contiguous 512 B run of one k row (round 13's mistake was exactly this).
- Do not add any barrier, shared buffer, atomics, memset, cudaMalloc or second kernel (rounds 1 and 11 lost correctness on those).
- Report in your summary: registers per thread, spill or not, and dram__bytes_read.pct_of_peak_sustained_elapsed, dram__cycles_active, dram__bytes_read. If the time is not below 0.5305 ms, say so plainly - the next round will restore round 10's kernel unchanged and treat the DRAM wall as final.