BASE: round 7 (0.5313 ms, kernel 533.8 us, 880.1 GB/s). Round 7 proved that instruction pressure is NOT the limit: mio_throttle fell 38.3 -> 20.0 and short_scoreboard 17.8 -> 9.9, yet the time did not move (533.9 -> 533.8 us) and long_scoreboard rose 67.2 -> 88.0. With dram__bytes_read = 96.60 % of peak sustained and dram__cycles_active = 97.13 %, the kernel is DRAM-bound at 16 warps/SM (33 % occupancy). The one axis never tested is warps per SM at a FIXED in-flight byte depth: round 7 has 16 warps and 16 loads in flight per thread; 32 warps with 8 loads in flight keeps the same 128 KB per SM outstanding while doubling the warps that can absorb latency jitter, and round 7's cheap A broadcast is what makes 32 warps affordable on the MIO queue (9 MIO instructions per iteration instead of 32). That is the experiment.

CHANGE (only the block shape; the load path, math and DRAM traffic stay identical):
- THREADS = 1024, BN = 256, NB = N/BN = 112, grid = 112 (one block per SM), VEC = 8, NSLOT = BN/VEC = 32, KGRP = THREADS/NSLOT = 32, KC = K/KGRP = 256 k rows per thread, UNROLL = 8 -> 256/8 = 32 exact iterations.
- `const int s = threadIdx.x % NSLOT;` (columns n0 + s*8 .. +8), `const int g = threadIdx.x / NSLOT;` (g in 0..31 = warp id), `const int n0 = blockIdx.x * BN;`. A warp is still one k group x 32 slots = one contiguous 512 B run per load instruction.
- Consecutive-k row mapping (round 7's scheme, rescaled): group g of chunk j owns the 8 consecutive rows [256*j + 8*g, +8), so the A values of one iteration are ONE 16 B vector:
  ```
  const __half* bp = B + (std::size_t)(8 * g) * N + (n0 + s * VEC);
  constexpr int ASTEP = 256;                  // rows per chunk = KGRP * UNROLL
  for (int j = 0; j < KC / UNROLL; ++j) {     // 32 iterations
      const int arow = ASTEP * j + 8 * g;
      const int4 av = *reinterpret_cast<const int4*>(&sA[arow]);   // 8 A halves, 16 B aligned
      int4 v[UNROLL];
      #pragma unroll
      for (int u = 0; u < UNROLL; ++u) v[u] = __ldcs(reinterpret_cast<const int4*>(bp + (std::size_t)u * N));
      #pragma unroll
      for (int u = 0; u < UNROLL; ++u) accum8(acc, a_of(av, u), v[u]);   // half u of av
      bp += (std::size_t)ASTEP * N;
  }
  ```
  Coverage is exact: 32 groups x 8 rows = 256 rows per chunk x 32 chunks = 8192 = K; every thread covers 256 rows. `arow` is a multiple of 8 so the `LDS.128` is aligned. Issue the `LDS.128` AFTER the 8 `__ldcs` loads so its latency overlaps.
- Prologue: prefetch the first `int4 v0[UNROLL]` (8 loads) BEFORE the A staging copy; then stage A (`APASS = K/(THREADS*VEC) = 1` pass of int4 copies with 1024 threads), `__syncthreads()`, accumulate v0, then the remaining 31 iterations.
- `__launch_bounds__(1024, 1)`: registers MUST stay <= 64 (1024 x 64 = 65536 = the whole register file). Payload is 8 int4 = 32 registers plus ~25 of overhead, so 64 is reachable, but this is the one hard constraint of the round. If ptxas reports more than 64 registers or ANY local-memory spill, do not ship it: revert to round 7's kernel unchanged (THREADS = 512, KGRP = 16, UNROLL = 16) and say so in the summary.
- Epilogue: KGRP = 32 partials x 256 columns = 32 KB, which no longer fits in the 16 KB `sA`, so fold in two phases (deterministic, no atomics, every address written by exactly one thread per phase):
  ```
  __syncthreads();
  float* red = reinterpret_cast<float*>(sA);          // 16 x 256 FP32 = 16384 B = sA
  const int col = s * VEC;
  if (g < 16) { *reinterpret_cast<float4*>(red + g*BN + col) = make_float4(acc.a0,acc.a1,acc.a2,acc.a3);
                *reinterpret_cast<float4*>(red + g*BN + col + 4) = make_float4(acc.a4,acc.a5,acc.a6,acc.a7); }
  __syncthreads();
  if (g >= 16) { float4 p0 = *reinterpret_cast<const float4*>(red + (g-16)*BN + col);
                 float4 p1 = *reinterpret_cast<const float4*>(red + (g-16)*BN + col + 4);
                 *reinterpret_cast<float4*>(red + (g-16)*BN + col) = make_float4(p0.x+acc.a0, p0.y+acc.a1, p0.z+acc.a2, p0.w+acc.a3);
                 *reinterpret_cast<float4*>(red + (g-16)*BN + col + 4) = make_float4(p1.x+acc.a4, p1.y+acc.a5, p1.z+acc.a6, p1.w+acc.a7); }
  __syncthreads();
  if (threadIdx.x < BN) { float sum = 0.f; #pragma unroll for (int q = 0; q < 16; ++q) sum += red[q*BN + threadIdx.x]; C[n0 + threadIdx.x] = sum; }
  ```
  The three barriers are outside the k loop, so they cost nothing measurable.

KEEP EXACTLY AS IN ROUND 7: `__ldcs` + `int4` for every B load (SASS must still show one `LDG.E.EF.128` per 16 B, 8 per iteration), `int4` for the A staging copy, `accum8(Acc8&, float, const int4&)` with `__half22float2` + 8 FP32 `fmaf`, the single `__shared__ __align__(16) __half sA[K]` (16 KB) staged once per block, no `__syncthreads()` inside the k loop, `__restrict__` pointers, the literal kernel name `gemm_kernel`, and `launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream)` launching `gemm_kernel<<<NB, THREADS, 0, stream>>>(A, B, C)`. No static or `__device__` state, no second kernel, no DRAM partials, no value-dependent branching, no input mutation.

WHY IT COULD WIN: identical DRAM traffic (469.8 MB, B read exactly once), identical 512 B warp runs, identical 128 KB in flight per SM, but twice as many warps to hide the residual latency and to keep the memory pipeline fed between iterations. Round 7 showed the MIO queue now has headroom, so the extra warps should not recreate mio_throttle.

PITFALLS:
- Do NOT change BN, NB, the grid or VEC. Do NOT raise UNROLL above 8 (32 payload registers + overhead would break the 64-register cap).
- Do NOT use 1024 threads with BN = 128 (NSLOT = 16 would make a warp span two k rows again).
- Verify coverage asserts in code: `static_assert(KGRP * UNROLL == ASTEP)`, `static_assert(K % ASTEP == 0)`, `static_assert(KC % UNROLL == 0)`, `static_assert(16 * BN * sizeof(float) <= K * sizeof(__half))`, `static_assert(NSLOT * KGRP == THREADS)`.
- Report in your summary: registers per thread, spill or not, SASS counts per iteration (LDG.E.EF.128 and LDS), and the measured dram__bytes_read.pct_of_peak_sustained_elapsed / dram__cycles_active. If it is not faster than 0.5309 ms, say so plainly - the next round will treat the DRAM wall as final and stop changing the memory path.