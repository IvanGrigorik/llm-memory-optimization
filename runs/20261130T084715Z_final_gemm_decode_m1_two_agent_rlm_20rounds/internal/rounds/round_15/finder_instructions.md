BASE: round 10 (0.5305 ms) - the fastest. Rounds 11-14 (0.5335, 0.5314, 1.679, 0.5310) all failed to beat it. Established facts, do not re-test them: (a) traffic is minimal and ideal - dram__bytes_read = 469.8 MB = K*N*2, L1 sectors 1.0x ideal, B read exactly once; (b) DRAM is at 96.6-96.7 % of peak sustained read and 97.2 % of cycles active, i.e. ~881 GB/s of the 911 GB/s the hardware can sustain, so only ~14 us of refresh/turnaround overhead is left; (c) in-flight depth, warp count, occupancy, block staggering, longer DRAM runs, shared-vs-L1 A broadcast and instruction count are ALL neutral (rounds 6-14); (d) a warp load instruction must stay ONE contiguous 512 B run of ONE k row - round 13 collapsed to 30 % of peak read and 1.68 ms when lanes spanned 16 k rows. So this round does not touch memory behaviour at all; it removes the k-loop's control overhead and gives ptxas a longer straight-line window to keep the load queue full.

CHANGE (single idea: fully unrolled k loop):
- Start from round 10's file and change ONLY the k loop. Keep every constant: BN = 256, NB = N/BN = 112 blocks (grid = 112, one block per SM), THREADS = 512, VEC = 8, NSLOT = 32 (`s = threadIdx.x % 32`), KGRP = 16 (`g = threadIdx.x / 32`), KC = K/KGRP = 512 k rows per thread, `__ldcs` + `int4` for every B load, `__ldg` + `int4` for the A vectors, `accum8(Acc8&, float, const int4&)` with `__half22float2` + 8 FP32 `fmaf`, `__stcs` C stores, `__restrict__`, the 16 KB `__shared__` reduce buffer for the epilogue with its single `__syncthreads()`, the literal name `gemm_kernel`, single launch from `launch_gemm`.
- Set `constexpr int UNROLL = 8;` and `constexpr int ASTEP = KGRP * UNROLL;` = 128 rows per chunk, `constexpr int NCHUNK = K / ASTEP;` = 64 chunks. Each thread still covers 8 * 64 = 512 k rows (unchanged).
- Unroll the outer loop COMPLETELY with `#pragma unroll NCHUNK`, so the whole 64-iteration loop becomes one straight-line body of 512 loads with no loop counter, no branch, and no pointer arithmetic per iteration (use compile-time offsets from a single base pointer):
  ```
  const __half* base = B + (std::size_t)(8 * g) * N + (n0 + s * VEC);
  #pragma unroll
  for (int j = 0; j < NCHUNK; ++j) {                    // 64, fully unrolled
      const int arow = ASTEP * j + 8 * g;                // 8 consecutive rows -> one 16 B A vector
      const int4 av  = __ldg(reinterpret_cast<const int4*>(A + arow));
      int4 v[UNROLL];
      #pragma unroll
      for (int u = 0; u < UNROLL; ++u)
          v[u] = __ldcs(reinterpret_cast<const int4*>(base + (std::size_t)(ASTEP * j + u) * N));
      #pragma unroll
      for (int u = 0; u < UNROLL; ++u) accum8(acc, a_of(av, u), v[u]);
  }
  ```
  (Write it exactly this way, with the loop index folded into compile-time offsets; if the compiler refuses to unroll 64 iterations, add `#pragma unroll 8` and say so, but do not change the loop body.)
- Everything after the loop (epilogue) is byte-identical to round 10.

WHY IT COULD WIN: the loop-control instructions and the per-iteration pointer increment disappear, and ptxas sees a 512-load straight-line body, so it can hoist loads across chunk boundaries instead of waiting for the loop back-edge. Expected gain is small (<1 %); if it is not below 0.5305 ms, say so plainly in your summary - that result confirms the DRAM wall and the next round will restore round 10's rolled loop unchanged.

PITFALLS:
- Do NOT change BN, NB, THREADS, NSLOT, KGRP, VEC, the grid, the epilogue or the load type, and do NOT reorder lanes: a warp must keep reading one contiguous 512 B run of one k row.
- Do not let the full unroll push registers above 128 or cause ANY local-memory spill (check the ptxas output). If it spills, fall back to `#pragma unroll 8` and report it; a spill is strictly worse than round 10.
- Coverage must stay exact: 16 groups x 8 rows = 128 rows per chunk x 64 chunks = 8192 = K; `A + arow + 8` stays inside A for every (j, g).
- Add `static_assert(NSLOT * KGRP == THREADS)`, `static_assert(KGRP * UNROLL == ASTEP)`, `static_assert(K % ASTEP == 0)`, `static_assert(N % BN == 0)`.
- Report in your summary: registers per thread, spill or not, whether the unroll was accepted, and dram__bytes_read.pct_of_peak_sustained_elapsed / dram__cycles_active.