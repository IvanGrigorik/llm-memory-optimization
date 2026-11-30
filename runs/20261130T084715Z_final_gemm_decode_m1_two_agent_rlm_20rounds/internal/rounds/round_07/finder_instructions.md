BASE: round 6 (0.5309 ms, kernel 533.9 us, 879.9 GB/s, dram__bytes_read = 96.58 % of peak sustained, dram__cycles_active = 97.14 %, ideal sectors, 93 registers, NO spill). The DRAM traffic is minimal and irreducible, so this round removes instruction pressure from the MIO queue instead: it is the second-largest stall and it is self-inflicted.

MEASURED PROBLEM: stall reasons per issued instruction are long_scoreboard 67.2, mio_throttle 38.3, short_scoreboard 17.8, lg_throttle 10.3. The MIO/LSU queue is shared by LDG and LDS, and the current code issues EIGHT `LDS.U16` (one broadcast A value per k row, each followed by `HADD2.F32`) for every EIGHT 16 B B-loads. That doubles the number of MIO instructions for no benefit, and `mio_throttle` is exactly "waiting for the MIO instruction queue to be not full". DRAM is idle 2.9 % of elapsed cycles (15.4 us); part of that idle is this queue pressure.

CHANGE (one idea: vectorized A broadcast over consecutive k rows):
1. Row mapping. Give each thread EIGHT (or sixteen) CONSECUTIVE k rows per iteration instead of rows spaced KGRP apart, so its A values form one contiguous 16 B vector that one `LDS.128` fetches.
   With UNROLL = 16 (keep round 6's depth), group g (0..15) of chunk j (0..31) covers rows [256*j + 16*g, +16). Coverage is exact: 16 groups x 16 rows = 256 rows per chunk, 32 chunks x 256 = 8192 = K, and each thread still covers 512 rows.
   ```
   const __half* bp = B + (std::size_t)(16 * g) * N + (n0 + s * VEC);   // n0 = blockIdx.x*BN
   const int ASTEP = 256;            // rows per chunk
   for (int j = 0; j < 32; ++j) {
       const int arow = ASTEP * j + 16 * g;                       // 16 consecutive A values
       const int4 av0 = *reinterpret_cast<const int4*>(&sA[arow]);       // halves arow+0..7
       const int4 av1 = *reinterpret_cast<const int4*>(&sA[arow + 8]);   // halves arow+8..15
       int4 v[UNROLL];
       #pragma unroll
       for (int u = 0; u < UNROLL; ++u)
           v[u] = __ldcs(reinterpret_cast<const int4*>(bp + (std::size_t)u * N));  // u*N: consecutive rows
       // accumulate: a_u = half number u of (av0, av1) -> u<8 from av0, u>=8 from av1
       #pragma unroll
       for (int u = 0; u < UNROLL; ++u) accum8(acc, a_of(av0, av1, u), v[u]);
       bp += (std::size_t)ASTEP * N;
   }
   ```
   where `a_of` extracts half u: `u & 1 ? hi : lo` of `__half2` at word `u >> 1` of the 4-word vector, i.e. `__half2 h = *reinterpret_cast<const __half2*>(&av0.x) + (u>>1)` style indexing; convert with `__half2float` (the compiler emits the same `HADD2.F32` as today). `arow` is a multiple of 8, so both `LDS.128` are 16 B aligned.
   Net effect: A reads drop from 16 `LDS.U16` per iteration to 2 `LDS.128`, i.e. 8x fewer MIO instructions, with zero change in DRAM traffic and no change in coalescing (a warp is still 32 slots x 16 B = one contiguous 512 B run per load).
   If ptxas reports more than 128 registers or any spill, use the UNROLL = 8 variant instead: group g of chunk j covers rows [128*j + 8*g, +8), 64 iterations, ONE `LDS.128` per iteration, `bp += 128*N`.

2. Everything else stays byte-identical to round 6: BN = 256, NB = 112 blocks (grid 112), THREADS = 512, NSLOT = 32 (`s = threadIdx.x % 32`), KGRP = 16 (`g = threadIdx.x / 32`), VEC = 8, `__launch_bounds__(512)` with no min-blocks, the prologue prefetch of the first UNROLL loads issued BEFORE the A staging copy and its `__syncthreads()`, the single 16 KB `__shared__ __align__(16) __half sA[K]` staged once with `int4` copies (APASS = 2), `__ldcs` + `int4` for every B load (the SASS must still show one `LDG.E.EF.128` per 16 B), `accum8(Acc8&, float, const int4&)` with `__half22float2` + 8 FP32 `fmaf`, no `__syncthreads()` inside the k loop, and the in-block split-K epilogue (sA reused as 16 x 256 FP32 partials = 16384 B, two `float4` stores per thread, `__syncthreads()`, then `if (threadIdx.x < BN)` sums `red[q*BN + threadIdx.x]` for q = 0..15 and writes C coalesced).
   Keep the literal kernel name `gemm_kernel` and `launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream)` launching `gemm_kernel<<<NB, THREADS, 0, stream>>>(A, B, C)`. No static or `__device__` state, no second kernel, no DRAM partials, no value-dependent branching, no input mutation.

WHY: DRAM is already 97 % busy, so the only way to gain is to stop starving it. Cutting the per-iteration MIO instruction count from 32 (16 LDG + 16 LDS) to 18 (16 LDG + 2 LDS) removes the queue pressure that shows up as `mio_throttle` 38.3 and frees issue slots for the loads. Expected: 0.5-1.5 % if the MIO queue is part of the 2.9 % DRAM idle, 0 if it is not.

PITFALLS:
- Do NOT change BN, NB, THREADS, NSLOT, KGRP, the grid or the epilogue sizes: rounds 4-6 proved those are right, and this round must isolate the A-broadcast change.
- The new row mapping must still cover every k row exactly once (16 groups x 16 rows per chunk x 32 chunks = 8192) - verify with the static asserts: `K % (ASTEP) == 0`, `ASTEP == KGRP * UNROLL`, `KC % UNROLL == 0`, and that `sA[arow..arow+16]` never exceeds K.
- Do not read A from global memory per iteration, and do not try to keep 512 A values in registers: only the 16 values of the current iteration go to registers.
- Report in your summary: registers per thread, spill or not, the SASS instruction mix of one loop iteration (count of `LDG.E.EF.128` and of `LDS`), plus dram__bytes_read.pct_of_peak_sustained_elapsed and dram__cycles_active. If it is not faster, say so plainly; the next round will revert to round 6's scalar A broadcast and stop touching the memory path.