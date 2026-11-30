BASE: round 10 (0.5305 ms) - still the fastest. Do not build on round 11 (0.5335) or round 12 (0.5314). Round 10's profile: dram__bytes_read = 96.71 % of peak sustained, dram__cycles_active = 97.24 %, 40 registers, ideal sectors, no pre-loop barrier. Rounds 5-12 all landed in 0.5305-0.5335 (0.6 % band), and rounds 6/7/8/9/12 proved that in-flight depth, warp count, instruction count and block staggering are all irrelevant: the kernel is purely DRAM-bandwidth-bound. The only fixed cost left INSIDE the kernel is the epilogue: a block-wide `__syncthreads()`, 16 KB of shared partials, and a 16-way shared re-read, during which that block issues no DRAM traffic at all, and where the slowest of the 16 warps gates the whole block. This round deletes the barrier and the shared memory entirely by putting the 16 split-K partials of a column inside ONE warp and reducing them with shuffles.

CHANGE (single idea: barrier-free warp-shuffle epilogue, no shared memory at all):
- Keep every constant of round 10: BN = 256, NB = N/BN = 112 blocks (grid = 112, one block per SM), THREADS = 512, VEC = 8, UNROLL = 16, KGRP = 16, KC = 512 k rows per thread, ASTEP = KGRP*UNROLL = 256 rows per chunk, NCHUNK = K/ASTEP = 32 iterations, `__launch_bounds__(512)`, `__ldcs` + `int4` for every B load, `__ldg` + `int4` for the A vector, `accum8(Acc8&, float, const int4&)` with `__half22float2` + 8 FP32 `fmaf`, `__stcs` for C, `__restrict__`, the literal kernel name `gemm_kernel`, single launch from `launch_gemm`.
- DELETE the `__shared__ __align__(16) __half sA[K]` declaration, the reduce buffer, and every `__syncthreads()`: the kernel must contain ZERO barriers and ZERO shared memory.
- NEW THREAD MAPPING (this is the crux - the 16 k groups must sit inside one warp):
  ```
  const int lane = threadIdx.x & 31;          // 0..31
  const int warp = threadIdx.x >> 5;          // 0..15
  const int s    = 2 * warp + (lane >> 4);    // column slot 0..31  -> columns n0 + s*8 .. +8
  const int g    = lane & 15;                 // k group 0..15, all 16 groups of a slot in one warp
  const int n0   = blockIdx.x * BN;
  const __half* bp = B + (std::size_t)(16 * g) * N + (n0 + s * VEC);
  for (int j = 0; j < NCHUNK; ++j) {          // 32 iterations
      const int arow = ASTEP * j + 16 * g;    // 16 consecutive rows -> 32 B of A
      const int4 av0 = __ldg(reinterpret_cast<const int4*>(A + arow));
      const int4 av1 = __ldg(reinterpret_cast<const int4*>(A + arow + 8));
      int4 v[UNROLL];
      #pragma unroll
      for (int u = 0; u < UNROLL; ++u) v[u] = __ldcs(reinterpret_cast<const int4*>(bp + (std::size_t)u * N));
      #pragma unroll
      for (int u = 0; u < UNROLL; ++u) accum8(acc, a_of(av0, av1, u), v[u]);
      bp += (std::size_t)ASTEP * N;
  }
  ```
  Coverage is exact: slots 2*warp + (lane>>4) for warp 0..15 and lane>>4 in {0,1} gives all 32 slots; group g = lane & 15 gives all 16 groups; 16 groups x 16 rows = 256 rows per chunk x 32 chunks = 8192 = K; 112 blocks x 256 columns = 28672 = N. Note each load instruction now covers 2 column slots x 16 k rows = two 256 B runs (rounds 4 and 12 measured that pattern as neutral vs 512 B, so this costs nothing measurable).
- EPILOGUE, no barrier:
  ```
  #pragma unroll
  for (int off = 8; off >= 1; off >>= 1) {          // butterfly over the 16 lanes of a slot
      acc.a0 += __shfl_down_sync(0xffffffffu, acc.a0, off, 16);
      ... same for a1..a7 ...
  }
  if (g == 0) {                                     // lanes 0 and 16 hold the final sums
      float* c = C + n0 + s * VEC;
      __stcs(reinterpret_cast<float4*>(c),     make_float4(acc.a0, acc.a1, acc.a2, acc.a3));
      __stcs(reinterpret_cast<float4*>(c + 4), make_float4(acc.a4, acc.a5, acc.a6, acc.a7));
  }
  ```
  `__shfl_down_sync` with width = 16 keeps the reduction inside each 16-lane half-warp, so lane 0 sums slot 2*warp and lane 16 sums slot 2*warp+1. Both stores are 16 B aligned (`s*VEC` is a multiple of 8 halves = 16 B in C's float units: `n0 + s*8` floats is 32 B aligned). Each C element is written exactly once, deterministically (fixed shuffle tree, no atomics, no memset, no second kernel, no buffer allocation).

KEEP: `__ldcs` on every B load with `int4` (SASS must show exactly 16 `LDG.E.EF.128` per iteration - never a struct of `__half2`), `__ldg` + `int4` for A with no staging and no prologue barrier, `accum8` unchanged, FP32 `fmaf` accumulation, `__stcs` for the C stores, `__restrict__` pointers, the literal `gemm_kernel` name, and `launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream)` launching a single `gemm_kernel<<<NB, THREADS, 0, stream>>>(A, B, C)`. No cudaMalloc, no cudaMemset, no static or `__device__` state, no atomics (rounds 1 and 11 lost correctness on those patterns; do not reintroduce them), no value-dependent branching, no input mutation.

WHY IT COULD WIN: it removes the last block-wide barrier (measured barrier stall 1.18 per issued instruction in round 10) and the 16 KB shared allocation, so each warp retires independently and the block stops waiting for its slowest warp; the 8 shared-memory reads per output column and 2 shared writes per thread also disappear. Expected gain is small (the DRAM bus is 97.2 % active), so treat anything below 0.5305 ms as a win and anything at or above it as "the wall".

PITFALLS:
- `__shfl_down_sync` must use width 16 and the full 0xffffffff mask (all 32 lanes are active at that point - do not guard the shuffle with `if (g == 0)` or with any divergent branch, or the sync becomes invalid).
- The shuffle loop must reduce all 8 accumulators, and the final store must be done only by lanes with g == 0 (two lanes per warp: 0 and 16).
- Coverage asserts to add: `static_assert(NSLOT * KGRP == THREADS)` with NSLOT = 32, `static_assert(KGRP * UNROLL == ASTEP)`, `static_assert(K % ASTEP == 0)`, `static_assert(N % BN == 0)`.
- Report in your summary: registers per thread, spill or not, that the SASS has 0 `BAR.SYNC` and 16 `LDG.E.EF.128` per iteration, plus dram__bytes_read.pct_of_peak_sustained_elapsed and dram__cycles_active. If it is not below 0.5305 ms, say so plainly - the next round will revert to round 10 unchanged and treat the DRAM wall as final.