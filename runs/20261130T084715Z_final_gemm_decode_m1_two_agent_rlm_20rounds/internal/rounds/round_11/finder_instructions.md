BASE: round 10 (0.5305 ms, kernel 533.2 us, 881.1 GB/s, 40 registers, dram__bytes_read = 96.71 % of peak sustained, dram__cycles_active = 97.24 %, barrier stall down to 1.18, no pre-loop barrier). It is the best so far and every supply-side knob is now proven irrelevant (rounds 7/8/9 changed instruction count, warps and pipelining with zero effect). The one hypothesis never tested is DRAM PAGE LOCALITY: today each block owns BN = 256 columns, so it reads only 512 B of a k row and then jumps 57,344 B to the next row; the GPU as a whole juggles 112 blocks x 256 rows = 28,672 tiny 512 B segments at once. This round makes every block read 2 KB of each row instead of 512 B (4x longer runs, 4x fewer concurrent segments) at the cost of one extra tiny kernel. Keep everything else from round 10.

NEW DECOMPOSITION (4x wider column tile, split-K across blocks to keep 112 blocks):
- BN = 1024 columns per block, NB = N/BN = 28 column tiles, KSPL = 4 k splits, grid = dim3(NB = 28, KSPL = 4) = 112 blocks (still one block per SM, still perfectly balanced).
- THREADS = 512, VEC = 8, NSLOT = BN/VEC = 128 column slots, KGRP = THREADS/NSLOT = 4 k groups, KC = K/KSPL = 2048 k rows per block, UNROLL = 16, ASTEP = KGRP*UNROLL = 64 rows per chunk, NCHUNK = KC/ASTEP = 32 iterations.
- `const int s = threadIdx.x % NSLOT;` (columns n0 + s*8 .. +8), `const int g = threadIdx.x / NSLOT;` (g in 0..3), `const int n0 = blockIdx.x * BN;`, `const int kbase = blockIdx.y * KC;`.
- A warp is still 32 slots x 16 B = one contiguous 512 B run, but now the 4 warps of a group cover slots 0..127 = the SAME k row, so the block issues 2 KB of consecutive addresses per row (from 4 warps back to back). That is the whole point of the round.
- k mapping, consecutive rows per thread (round 7/10 scheme): group g of chunk j owns the 16 consecutive rows `kbase + ASTEP*j + 16*g .. +16`, so its A values are two 16 B vectors read from global with `__ldg` (A stays L1-resident, 16 KB):
  ```
  const __half* bp = B + (std::size_t)(kbase + 16 * g) * N + (n0 + s * VEC);
  for (int j = 0; j < NCHUNK; ++j) {                       // 32 iterations
      const int arow = kbase + ASTEP * j + 16 * g;
      const int4 av0 = __ldg(reinterpret_cast<const int4*>(A + arow));
      const int4 av1 = __ldg(reinterpret_cast<const int4*>(A + arow + 8));
      int4 v[UNROLL];
      #pragma unroll
      for (int u = 0; u < UNROLL; ++u) v[u] = __ldcs(reinterpret_cast<const int4*>(bp + (std::size_t)u * N));
      #pragma unroll
      for (int u = 0; u < UNROLL; ++u) accum8(acc, a_of(av0, av1, u), v[u]);   // half u of the 16
      bp += (std::size_t)ASTEP * N;
  }
  ```
  Coverage is exact: 4 groups x 16 rows = 64 rows per chunk x 32 chunks = 2048 = KC; 4 k splits x 2048 = 8192 = K; each thread covers 512 k rows. `arow` is a multiple of 8 halves, so both A loads are 16 B aligned.
- Epilogue, no shared memory and NO barrier at all (delete `sA`, delete every `__syncthreads()`, delete the reduce buffer): each thread writes its 8 accumulators to the split-K partial buffer at `P + (std::size_t)blockIdx.y * N + n0 + s * VEC` as two `float4` stores.
- `__launch_bounds__(512)` (no min-blocks; one block per SM, up to 128 registers; payload is 16 int4 = 64 registers, so ~95 total).
- Second kernel, same stream, immediately after: `reduce_kernel<<<28, 256, 0, stream>>>(P, C)` with `const int idx = (blockIdx.x * 256 + threadIdx.x) * 4;` (28*256*4 = 28672 = N exactly), summing `float4` from `P + (std::size_t)q * N + idx` for q = 0..3 and writing one `__stcs` `float4` to `C + idx`. 28 blocks x 256 threads, each C element written exactly once, deterministically, in FP32.
- Buffer: `static float* gP = nullptr; if (!gP) cudaMalloc(&gP, (std::size_t)KSPL * N * sizeof(float));` inside `launch_gemm` (458,752 B). Allocation only, no cached data, nothing freed or reused. This is exactly the pattern that PASSED correctness in round 2 - do NOT use a file-scope `__device__` array (that is what failed in round 1).

KEEP EXACTLY AS IN ROUND 10: `__ldcs` + `int4` for every B load (SASS must show exactly 16 `LDG.E.EF.128` per iteration, one per 16 B), `__ldg` + `int4` for A (no A staging, no shared A), `accum8(Acc8&, float, const int4&)` with `__half22float2` + 8 FP32 `fmaf`, no barrier inside the k loop, `__restrict__` pointers, the literal kernel name `gemm_kernel` for the main kernel, and `launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream)` launching both kernels on that same stream. No library calls, no input mutation, no value-dependent branching, no hard-coded outputs.

WHY IT COULD WIN: the kernel is at 96.7 % of peak-sustained read with 2.76 % of DRAM cycles idle (14.7 us). Longer contiguous runs per row are the only remaining candidate explanation for that idle: they let the memory controller keep a DRAM page open for 2 KB instead of 512 B and cut the number of concurrently interleaved address streams 4x. The overhead bought for it is ~3 us (one small launch + 458 KB of L2-resident partial traffic), so a real locality gain shows up as a net win; if the idle is refresh/turnaround, this will be 3-4 us SLOWER, which is also a useful, decisive answer.

PITFALLS:
- Do NOT change BN away from 1024 or KSPL away from 4: 28 x 4 = 112 blocks = one per SM is the balance point, and 2 KB runs is the point of the test.
- Do NOT let a warp span two k rows: NSLOT = 128 must stay a multiple of 32 (it is 4 warps per row).
- Coverage asserts to add in code: `static_assert(NSLOT * KGRP == THREADS)`, `static_assert(KGRP * UNROLL == ASTEP)`, `static_assert(KC % ASTEP == 0)`, `static_assert(K % KSPL == 0)`, `static_assert(N % BN == 0)`, `static_assert(28 * 256 * 4 == N)`.
- Report in your summary: registers per thread, spill or not, the per-iteration SASS count of `LDG.E.EF.128`, the two kernel durations if you can infer them, plus dram__bytes_read.pct_of_peak_sustained_elapsed and dram__cycles_active. If the total is not below 0.5305 ms, say so plainly - the next round will revert to round 10 and treat the DRAM wall as final.