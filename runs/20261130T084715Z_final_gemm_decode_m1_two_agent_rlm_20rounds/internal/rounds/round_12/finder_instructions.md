BASE: round 10 (0.5305 ms) - the fastest round so far. Do NOT build on round 11: its 2 KB row runs were neutral and it paid ~3 us for a memset + atomics (0.5335 ms), and its first submission failed correctness. Diagnosis from the round-10 profile: dram__bytes_read = 96.71 % of peak sustained, dram__cycles_active = 97.24 %, 40 registers, ideal sectors, and the 2.76 % (14.7 us) of DRAM idle that is left is now almost entirely a global END-OF-KERNEL BUBBLE: all 112 blocks do identical work and finish at the same instant, so for the last ~1-2 us the whole GPU is in the epilogue (barriers + shared reduce + C store) and issues no DRAM reads at all. Round 11 also showed that DRAM page locality is already optimal - the 112 blocks together cover each 57 KB row completely and contiguously - so do not change column tiling.

CHANGE (one idea: two blocks per SM so one block's epilogue overlaps the other block's loads). Start from round 10's file and change only the tiling constants and the epilogue sizes:
- BN = 128 columns per block, NB = N/BN = 224 blocks (grid = 224), THREADS = 512 -> 2 blocks per SM (224 = 1.58 x 142; __launch_bounds__(512, 2) so registers stay <= 64; round 10 used 40 with 16 loads in flight, so 8 loads in flight leaves plenty of headroom).
- VEC = 8, NSLOT = BN/VEC = 16 column slots, KGRP = THREADS/NSLOT = 32 k groups, UNROLL = 8.
- Per-thread depth is unchanged from round 10: 32 warps/SM x 8 loads x 16 B = the same 128 KB in flight per SM as round 10's 16 warps x 16 loads.
- Consecutive-row mapping (round 10's scheme, rescaled): ASTEP = KGRP * UNROLL = 256 rows per chunk, NCHUNK = K / ASTEP = 32 chunks, so each thread covers UNROLL * NCHUNK = 256 k rows and each block covers all K = 8192 rows for its 128 columns:
  ```
  const int s   = threadIdx.x % NSLOT;            // column slot: cols n0 + s*8 .. +8
  const int g   = threadIdx.x / NSLOT;            // k group 0..31
  const int n0  = blockIdx.x * BN;
  const __half* bp = B + (std::size_t)(8 * g) * N + (n0 + s * VEC);
  for (int j = 0; j < NCHUNK; ++j) {              // 32 iterations
      const int arow = ASTEP * j + 8 * g;         // 8 consecutive rows -> one 16 B A vector
      const int4 av  = __ldg(reinterpret_cast<const int4*>(A + arow));
      int4 v[UNROLL];
      #pragma unroll
      for (int u = 0; u < UNROLL; ++u) v[u] = __ldcs(reinterpret_cast<const int4*>(bp + (std::size_t)u * N));
      #pragma unroll
      for (int u = 0; u < UNROLL; ++u) accum8(acc, a_of(av, u), v[u]);
      bp += (std::size_t)ASTEP * N;
  }
  ```
  Coverage is exact: 32 groups x 8 rows = 256 rows per chunk x 32 chunks = 8192 = K; 224 blocks x 128 columns = 28672 = N. `arow` is a multiple of 8 halves, so the A load is 16 B aligned.
- Epilogue (KGRP = 32 partials x 128 columns = 4096 floats = 16384 B = exactly `sA`), single phase, exactly ONE `__syncthreads()` between the partial stores and the sum:
  ```
  float* red  = reinterpret_cast<float*>(sA);
  float* mine = red + g * BN + s * VEC;                 // 32 B aligned, no slot written twice
  *reinterpret_cast<float4*>(mine)     = make_float4(acc.a0, acc.a1, acc.a2, acc.a3);
  *reinterpret_cast<float4*>(mine + 4) = make_float4(acc.a4, acc.a5, acc.a6, acc.a7);
  __syncthreads();                                      // the ONLY barrier in the kernel
  if (threadIdx.x < BN) {                               // 128 threads
      float sum = 0.f;
      #pragma unroll
      for (int q = 0; q < KGRP; ++q) sum += red[q * BN + threadIdx.x];   // stride 128 floats, conflict free
      __stcs(&C[n0 + threadIdx.x], sum);
  }
  ```
  There must be NO barrier before the partial stores (nothing writes `sA` before them) and no barrier after the sum.

KEEP EXACTLY AS IN ROUND 10: `__ldcs` + `int4` for every B load (the SASS must show exactly 8 `LDG.E.EF.128` per iteration, one per 16 B - never a struct of `__half2`), `__ldg` + `int4` for the A vector (no A staging, no shared A, no pre-loop barrier), `accum8(Acc8&, float, const int4&)` with `__half22float2` + 8 FP32 `fmaf`, `__stcs` for the C store, `__restrict__` pointers, no barrier inside the k loop, the literal kernel name `gemm_kernel`, and `launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream)` launching a SINGLE kernel `gemm_kernel<<<NB, THREADS, 0, stream>>>(A, B, C)`. No cudaMalloc, no cudaMemset, no static/`__device__` state, no second kernel, no atomics, no DRAM partials (both round 1's and round 11's first submissions failed correctness on exactly that pattern - do not reintroduce it).

WHY IT COULD WIN: the two blocks resident on each SM are independent, so when one enters its epilogue the other is still streaming B. That keeps the DRAM queue non-empty through the tail, which is the last measurable idle. Everything else (traffic 469.8 MB, per-SM in-flight bytes, warp coalescing at 256 B runs) is unchanged.

PITFALLS:
- Do not add a `__syncthreads()` anywhere except the single one in the epilogue, and do not let the epilogue read `red` before it.
- Coverage asserts to add: `static_assert(N % BN == 0)`, `static_assert(NSLOT * KGRP == THREADS)`, `static_assert(KGRP * UNROLL == ASTEP)`, `static_assert(K % ASTEP == 0)`, `static_assert(KGRP * BN * (int)sizeof(float) <= K * (int)sizeof(__half))`.
- Report in your summary: registers per thread, spill or not, blocks per SM, the per-iteration SASS count of `LDG.E.EF.128`, plus dram__bytes_read.pct_of_peak_sustained_elapsed and dram__cycles_active. If it is not below 0.5305 ms, say so plainly - the next round will revert to round 10 and treat the DRAM wall as final.