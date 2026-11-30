BASE: round 10 (0.5305 ms) - the fastest correct round. Rounds 11, 12 and 13 (0.5335, 0.5314, 1.679) all failed to beat it. Do not build on round 13.

WHAT ROUND 13 PROVED (important, use it): its thread mapping put the 16 k groups inside one warp (`g = lane & 15`), so a warp load instruction touched 16 different k rows 57 KB apart. Traffic and sectors stayed almost ideal (dram__bytes_read unchanged, L1 sectors 1.125x ideal) but dram__bytes_read.pct_of_peak_sustained_elapsed collapsed from 96.71 % to 30.27 % and the kernel took 1703 us instead of 533 us. So DRAM page locality inside a warp instruction is critical: a warp load must stay ONE contiguous 512 B run of ONE k row (lanes 0..31 read 16 B each, consecutive). Never let lanes of a warp span two k rows. Round 11 (2 KB vs 512 B runs) and round 12 (2 blocks/SM) already showed that making runs longer or blocks smaller buys nothing.

CHANGE (single idea: actually achieve the intended in-flight depth). Round 10 uses UNROLL = 16 but compiles to only 40 registers per thread, i.e. ptxas holds roughly 4-6 of the 16 int4 payloads in flight and re-uses the rest, so the memory-level parallelism the source asks for was never realised. This round raises the requested depth and the register budget so ptxas can keep the whole payload live:
- Keep every constant and every line of round 10: BN = 256, NB = N/BN = 112 blocks (grid = 112, one block per SM), THREADS = 512, VEC = 8, NSLOT = 32 (`s = threadIdx.x % 32`), KGRP = 16 (`g = threadIdx.x / 32`), `__ldcs` + `int4` for every B load, `__ldg` + `int4` for A (no staging, no prologue barrier), `accum8(Acc8&, float, const int4&)` with `__half22float2` + 8 FP32 `fmaf`, `__stcs` C stores, `__restrict__`, the literal kernel name `gemm_kernel`, single kernel launch from `launch_gemm`.
- Set `constexpr int UNROLL = 32;` -> `constexpr int ASTEP = KGRP * UNROLL;` = 512 rows per chunk, `constexpr int NCHUNK = K / ASTEP;` = 16 iterations. Each thread still covers KC = K/KGRP = 512 k rows (unchanged), 32 per iteration.
- A for one iteration is now 32 consecutive halves = 64 B = four 16 B vectors:
  ```
  const int arow = ASTEP * j + UNROLL * g;                       // 32 consecutive rows
  const int4 av0 = __ldg(reinterpret_cast<const int4*>(A + arow));
  const int4 av1 = __ldg(reinterpret_cast<const int4*>(A + arow + 8));
  const int4 av2 = __ldg(reinterpret_cast<const int4*>(A + arow + 16));
  const int4 av3 = __ldg(reinterpret_cast<const int4*>(A + arow + 24));
  int4 v[UNROLL];
  #pragma unroll
  for (int u = 0; u < UNROLL; ++u) v[u] = __ldcs(reinterpret_cast<const int4*>(bp + (std::size_t)u * N));
  #pragma unroll
  for (int u = 0; u < UNROLL; ++u) accum8(acc, a_of(av0, av1, av2, av3, u), v[u]);   // half u of the 32
  bp += (std::size_t)ASTEP * N;
  ```
  with `bp = B + (std::size_t)(UNROLL * g) * N + (n0 + s * VEC)` before the loop. Coverage is exact: 16 groups x 32 rows = 512 rows per chunk x 16 chunks = 8192 = K; 112 blocks x 256 columns = 28672 = N. `arow` is a multiple of 8 halves, so all four A loads are 16 B aligned.
- `__launch_bounds__(512, 1)` so ptxas may use up to 128 registers (512 x 128 = 65536 = the whole register file, and only one block per SM exists anyway). This is the point of the round: give the compiler room to keep 32 loads in flight.
- Epilogue identical to round 10: sA (16 KB, `__shared__ __align__(16) __half sA[K]`) reused as 16 x 256 FP32 partials, two `float4` stores, ONE `__syncthreads()`, then `if (threadIdx.x < BN)` sums `red[q*BN + threadIdx.x]` for q = 0..15 and `__stcs` writes C.

WHAT MUST NOT CHANGE: the warp must keep reading ONE contiguous 512 B run of ONE k row (do not reorder lanes, do not put two k groups in a warp); `__ldcs` + `int4` for B (SASS must show exactly 32 `LDG.E.EF.128` per iteration, one per 16 B); `__ldg` + `int4` for A; `accum8`; `__stcs` for C; a single kernel, no atomics, no memset, no cudaMalloc, no static or `__device__` state, no second kernel (rounds 1 and 11 lost correctness on those patterns).

PITFALLS:
- If ptxas reports ANY local-memory spill, or more than 128 registers, or the kernel is not faster, revert to round 10's UNROLL = 16 unchanged and say so plainly in the summary - a spill adds DRAM traffic and is strictly worse.
- Do not add `__syncthreads()` anywhere except the single epilogue barrier; do not add a pre-loop barrier.
- Coverage asserts to add: `static_assert(NSLOT * KGRP == THREADS)`, `static_assert(KGRP * UNROLL == ASTEP)`, `static_assert(K % ASTEP == 0)`, `static_assert(N % BN == 0)`, `static_assert(KGRP * BN * (int)sizeof(float) <= K * (int)sizeof(__half))`.
- Report in your summary: registers per thread, spill or not, the per-iteration SASS count of `LDG.E.EF.128`, whether the loads are issued as one batch before the first `accum8`, plus dram__bytes_read.pct_of_peak_sustained_elapsed and dram__cycles_active. If it is not below 0.5305 ms, say so plainly.