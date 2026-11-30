BASE: round 7 (0.5313 ms). Rounds 6/7/8 measured 0.5309 / 0.5313 / 0.5324 ms, i.e. identical within noise, and the profiles agree: dram__bytes_read is 96.6 % of peak-sustained, dram__cycles_active 97.1 %, ideal sectors, and neither more warps (round 8: 66 % occupancy, 1024 threads) nor fewer MIO instructions (round 7) moved the time. So warps, occupancy, register count and instruction mix are all proven irrelevant. The remaining 15 us of gap can only come from how evenly the load requests are SUPPLIED to DRAM inside the k loop. All rounds so far use one buffer per iteration: issue N loads -> wait for the first -> accumulate all N -> issue the next N. That drains the memory pipeline at every iteration boundary (visible as long_scoreboard 88 in round 7, mio_throttle 20 in round 7 vs 47 in round 8). This round tests a true software pipeline: two rotating load buffers so the next iteration's loads are issued BEFORE the current iteration is accumulated.

CHANGE (single idea: double-buffered, software-pipelined k loop). Start from round 7's file and change only the k loop, its registers, and UNROLL:
- Keep: BN = 256, NB = N/BN = 112 blocks, grid 112, THREADS = 512, VEC = 8, NSLOT = 32 (`s = threadIdx.x % 32`), KGRP = THREADS/NSLOT = 16 (`g = threadIdx.x / 32`), KC = K/KGRP = 512 k rows per thread, `__launch_bounds__(512)` (no min-blocks: one block per SM, up to 128 registers), the 16 KB `__shared__ __align__(16) __half sA[K]` staged once with `int4` copies (APASS = 2), `__ldcs` + `int4` for every B load, `int4` for A, `accum8(Acc8&, float, const int4&)` with `__half22float2` + 8 FP32 `fmaf`, the in-block split-K epilogue (sA as 16 x 256 FP32 partials, two `float4` stores, `__syncthreads()`, 256 threads sum 16 rows and write C), `__restrict__`, the literal name `gemm_kernel`, and `launch_gemm` launching `gemm_kernel<<<NB, THREADS, 0, stream>>>(A, B, C)`.
- Set `constexpr int UNROLL = 8;` and `constexpr int ASTEP = KGRP * UNROLL;` (= 128 rows per chunk), `constexpr int NCHUNK = K / ASTEP;` (= 64). Group g of chunk j owns the 8 CONSECUTIVE rows [128*j + 8*g, +8), so its A values are one 16 B vector = one `LDS.128` (round 7's scheme, rescaled).
- Loop, unrolled by 2 with alternating buffers so there is no register-to-register copy:
```
  const __half* bp = B + (std::size_t)(8 * g) * N + (n0 + s * VEC);
  int4 bufA[UNROLL], bufB[UNROLL];
  #pragma unroll
  for (int u = 0; u < UNROLL; ++u) bufA[u] = __ldcs(reinterpret_cast<const int4*>(bp + (std::size_t)u * N));  // chunk 0
  bp += (std::size_t)ASTEP * N;
  int arow = 8 * g;
  for (int j = 1; j < NCHUNK; j += 2) {
      // issue chunk j into bufB, then consume chunk j-1 from bufA
      #pragma unroll
      for (int u = 0; u < UNROLL; ++u) bufB[u] = __ldcs(reinterpret_cast<const int4*>(bp + (std::size_t)u * N));
      bp += (std::size_t)ASTEP * N;
      const int4 av0 = *reinterpret_cast<const int4*>(&sA[arow]);      arow += ASTEP;
      #pragma unroll
      for (int u = 0; u < UNROLL; ++u) accum8(acc, a_of(av0, u), bufA[u]);
      // issue chunk j+1 into bufA, then consume chunk j from bufB
      #pragma unroll
      for (int u = 0; u < UNROLL; ++u) bufA[u] = __ldcs(reinterpret_cast<const int4*>(bp + (std::size_t)u * N));
      bp += (std::size_t)ASTEP * N;
      const int4 av1 = *reinterpret_cast<const int4*>(&sA[arow]);      arow += ASTEP;
      #pragma unroll
      for (int u = 0; u < UNROLL; ++u) accum8(acc, a_of(av1, u), bufB[u]);
  }
  // last chunk (index NCHUNK-1) still in bufA after the loop ends, because NCHUNK-1 = 63 is odd:
  const int4 avL = *reinterpret_cast<const int4*>(&sA[8 * g + ASTEP * (NCHUNK - 1)]);
  #pragma unroll
  for (int u = 0; u < UNROLL; ++u) accum8(acc, a_of(avL, u), bufA[u]);
```
  Careful with the loop bounds: the loop above runs j = 1, 3, 5, ..., 63 and each iteration issues two chunks (j and j+1) and consumes two chunks (j-1 and j), so after the loop the last issued chunk is j+1 = 64 which does not exist. Structure it so that exactly 64 chunks are issued and 64 consumed: iterate j = 1..63 in pairs, and handle the final consume outside the loop as sketched, or clamp with `if (bp < B + ...)`-free static logic. Get the counts right by construction (64 chunks, 63 loop issues + 1 prologue issue, 63 consumes inside + 1 outside) and verify with a `static_assert(NCHUNK == 64)` plus a comment showing the chunk indices; correctness here matters more than elegance.
- Prologue prefetch: keep issuing chunk 0 before the A staging copy and its `__syncthreads()` (round 7's overlap), i.e. fill `bufA` first, then stage A, then barrier, then enter the loop.
- Registers: two buffers of 8 int4 = 64 payload registers plus ~30 of overhead = ~95, under the 128 allowed for 512 threads and one block/SM. If ptxas reports > 128 registers or any local-memory spill, fall back to UNROLL = 4 (ASTEP = 64, NCHUNK = 128, two buffers = 32 payload registers) and keep the same double-buffered structure - do NOT fall back to the single-buffer loop, that is what rounds 6-8 already measured.

WHY THIS COULD WIN: DRAM is already 97 % busy, so the only remaining loss is request-supply gaps. With the double buffer, at every instant each warp has one buffer being consumed and one buffer of 8 loads in flight, so the SM's outstanding-request depth never drops to zero at an iteration boundary (today it does, once per iteration, 32-64 times per kernel). long_scoreboard 88 is the signature of those waits.

PITFALLS:
- Do NOT change BN, NB, THREADS, NSLOT, KGRP, the grid, the epilogue, the load type or `__ldcs`: rounds 4-8 already settled all of those; this round must isolate the pipelining.
- Do NOT add a `__syncthreads()` inside the k loop.
- Keep every `__ldcs` as a single 128-bit `LDG.E.EF.128` (check the SASS: 8 per half-iteration, not 16 or 32 narrower ones).
- Coverage must stay exact: 16 groups x 8 rows = 128 rows per chunk x 64 chunks = 8192 = K; each thread covers 512 rows; `sA[arow..arow+8]` never leaves K.
- Report in your summary: registers per thread, spill or not, the number of LDG.E.EF.128 in the loop body, and dram__bytes_read.pct_of_peak_sustained_elapsed, dram__cycles_active, long_scoreboard and mio_throttle. If it is not faster than 0.5309 ms, say so plainly: the next round will then accept 880 GB/s as the hardware wall and stop changing the memory path.