BASE: round 18 (0.5304 ms, kernel 533.5 us, 880.5 GB/s) - the fastest measured kernel, tied with round 17. KEEP its design; this final round makes ONE small latency change. Established and not to be re-tested: dram__bytes_read = 469.8 MB = K*N*2 (B read exactly once; no reuse is possible, B is 448 MiB vs 100 MB L2); L1 load sectors exactly ideal; dram__bytes_read.pct_of_peak_sustained_elapsed = 96.65 %, dram__cycles_active = 97.23 %, so only 14.8 us of DRAM idle remains (refresh/ramp, not code); 40 registers, no spill; exactly ONE barrier. Rounds 11-16 swept tiling, block count, occupancy, run length, chunk order, double buffering and full unrolling - all neutral or worse. Also fixed: a warp load must stay ONE contiguous 512 B run of ONE k row (round 13's 16-row-span mapping cost 3.1x).

THE ONE LATENCY LEFT IN THE LOOP: each iteration currently does `load A vector (2 x LDG.E.CONSTANT.128, L1 hit) -> __half22float2 -> 8 FP32 fmaf` for every one of its 16 k rows, and the A load sits at the HEAD of that dependency chain, once per iteration, for all 16 warps of the block. With only 16 warps per SM (one block/SM) there is little else to hide it. Prefetch it one iteration ahead.

CHANGE (single idea: two-stage A pipeline):
- Declare two A-vector registers and prime them before the loop, then inside the loop consume the current one and prefetch the next:
```
  // before the loop (j = 0's A vector):
  __half2 ahA[8], ahB[8];
  load_a16(ahA, A + 0 * ASTEP + UNROLL * g);        // existing helper, 32 B, 16 B aligned
  for (int j = 0; j < NCHUNK; ++j) {                 // NCHUNK = 32
      int4 v[UNROLL];
      #pragma unroll
      for (int u = 0; u < UNROLL; ++u)
          v[u] = __ldlu(reinterpret_cast<const int4*>(bp + (std::size_t)u * N));   // 16 B, one k row
      // prefetch NEXT chunk's A while this chunk's B loads are in flight
      if (j + 1 < NCHUNK) load_a16(ahB, A + (j + 1) * ASTEP + UNROLL * g);
      #pragma unroll
      for (int t = 0; t < 8; ++t) {
          const float2 f = __half22float2(ahA[t]);
          accum8(acc, f.x, v[2 * t]);
          accum8(acc, f.y, v[2 * t + 1]);
      }
      bp += CHSTEP;
      // swap the two register sets without touching memory
      #pragma unroll
      for (int t = 0; t < 8; ++t) ahA[t] = ahB[t];
  }
```
  (If the trailing register copy costs too much, write it as a 2x-unrolled loop with ahA/ahB alternating, exactly like a double buffer, as long as exactly NCHUNK = 32 chunks are consumed and the A index used for chunk j is `j * ASTEP + UNROLL * g`. Correctness first: every chunk must be multiplied by its own A values.)

- That is the ONLY change. Keep byte-identical: BN = 256, NB = N/BN = 112 blocks (grid = 112, one block per SM), THREADS = 512, VEC = 8, NSLOT = 32 (`s = threadIdx.x % 32`), KGRP = 16 (`g = threadIdx.x / 32`), KC = 512, UNROLL = 16 consecutive k rows per thread per iteration, ASTEP = 256, NCHUNK = 32, `__launch_bounds__(512)`, `__ldlu` + `int4` for every B load (16 per iteration, one 128-bit `LDG.E.LU.128` per 16 B - if you prefer, `__ldcs` is equally fast: rounds 17 and 18 measured identical, so do not spend effort on that choice), the `__ldg` A read path with no staging and no prologue barrier, `accum8` with `__half22float2` + 8 FP32 `fmaf`, the 16 KB `__shared__` `sA` reduce buffer, exactly ONE `__syncthreads()` (the one before the final sum - do not add another), `__stcs` C stores, `__restrict__`, the literal kernel name `gemm_kernel`, and `launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream)` launching a single `gemm_kernel<<<NB, THREADS, 0, stream>>>(A, B, C)`. No atomics, no memset, no cudaMalloc, no static or `__device__` state, no second kernel, no value-dependent branching, no input mutation.

WHY IT MIGHT WIN: it removes one L1-hit load latency per iteration from the critical path of every warp without changing a single byte of DRAM traffic or a single load's shape. Upside is small (the loop is DRAM-bound), but it is the last latency item that is not refresh.

PITFALLS:
- The A index MUST be `j * ASTEP + UNROLL * g` for the chunk being consumed, not for the chunk being loaded. Getting this wrong silently produces wrong results (round 11's first submission failed exactly this way) - verify by reading the loop as: consume ahA for chunk j, load ahB for chunk j+1, then swap.
- Do not read A out of bounds at j = NCHUNK-1: guard the prefetch with `if (j + 1 < NCHUNK)` or size the load to stop at `A + K`.
- Keep registers under 128 and report any spill. If ptxas spills or the kernel is slower than 0.5304 ms, say so plainly and restore round 18 exactly (the register copy is the first thing to remove).
- Report: registers per thread, spill or not, and dram__bytes_read.pct_of_peak_sustained_elapsed / dram__cycles_active.