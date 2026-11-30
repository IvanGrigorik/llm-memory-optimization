
GOAL: double the warps per SM to 20 while keeping round 11/12's lean inner loop, so the SM has enough independent warps to cover its ~10.6 cycles of stall per issued instruction. Evidence: rounds 11 and 12 both profile at 33.8 us / 88.8k cycles with 9.9 active warps/SM, `Issued Warp Per Scheduler` 0.23, `Warp Cycles Per Issued Instruction` 10.58, stalls math_pipe_throttle 3.08 + long_scoreboard 1.54 + barrier 1.40 + wait 1.34, DRAM 77 %, L1 35 %, ALU 18 %, tensor ~25 % - nothing saturated, just 2.5 warps per scheduler. Round 12's A-fragment dedup changed nothing measurable (LDSM still 706,560 total, 33.79 us), so it is not the lever; warp count is. Round 7 already proved the 20-warp shape fits the same 91.6 KB of shared memory; it just predates rounds 9-12's instruction diet, so combine them now.

## The change: 640 threads, 20 warps, warp = 32 rows x 8 columns

`grid(ceil(n/160), 2)` = 138 blocks unchanged, `blockDim = 640`, `__launch_bounds__(640, 1)`.
Block tile unchanged: rows `32*blockIdx.y` .. +31, columns `blockIdx.x*160` .. +159.
Warp mapping: `w = threadIdx.x >> 5` (0..19), `colBase = blockIdx.x*160 + 8*w`; warp = 2 m-tiles (rows 0..15, 16..31) x 1 n-tile (its 8 columns).
Per-warp registers: `float acc[2][4], ga[2][4], gb[2][4]`, `uint4` weight ring, A fragments, `uint b[2]` -> expect 60-80.
**Hard register cap: 102 per thread** (640 x 102 = 65,280 <= 65,536 per SM). Verify `registers_per_thread <= 102` and zero local-memory spills; if you exceed it, drop the A double buffer to round 11's 16-register per-k-step slots first, then the `ga`/`gb` split (single `gacc`) - but keep the fold expression `fmaf(sx, ga+gb, acc)` or `fmaf(sx, gacc, acc)` exactly consistent per output.

Inner loop per k-step (8 per 128-k chunk), helpers unchanged:
```
uint4 q = *(const uint4*)(ws + w*512 + (t>>1)*128 + gr*16);   // warp's own tile, 1 wavefront
uint w0 = (t&1) ? q.z : q.x, w1 = (t&1) ? q.w : q.y;
b[0] = deq_pair(w0 >> sh); b[1] = deq_pair(w1 >> sh);
ldm_x4(a0, ab + 32*t);                 // rows 0..15
ldm_x4(a1, ab + 16*XS*2 + 32*t);       // rows 16..31
mma16816(ga[0], a0, b); mma16816(ga[1], a1, b);   // 2 mma per k-step, 16 per chunk
```
Keep round 11/12's batching (4 k-steps of dequant before the mma), the (mt) rotation, the per-128-k fp32 fold, `deq_pair`, the fragment conventions and the epilogue mapping (`c0/c1` -> row gr, `c2/c3` -> row gr+8, columns `colBase + 2m`).

## Staging with 640 threads
- weights: one `cp.async` per thread stages the block's whole 10 KB chunk: `ti = blockIdx.x*20 + w` (clamped with `min(ti, ntiles-1)`), source `packed_w + ((size_t)gg*ntiles + ti)*512 + (lane*16)`, dest `wsm + stage*10240 + w*512 + lane*16`. This must equal the per-warp read slot `w*512` - they must agree or warps read other warps' columns.
- x: 1024 chunks of 16 B per 256-k unit, threads 0..511 copy 2 each with static offsets (`i = tid` and `i = tid + 512`; `r = i>>5`, `j = (i&31)*8`), threads 512..639 only commit.
- Unchanged: `xs[3][32][264]` (256-k units, 50,688 B) + 4 x 10,240 B warp-private weight stages = 91,648 B dynamic, `cudaFuncSetAttribute` kept, `cp_wait<1>`, one `cp_commit` per chunk, `__syncthreads()` only on even chunks, the `__syncwarp()` before the mid-pair weight-stage reuse, hoisted/incrementing pointers, `okW = (colBase + 8 <= n)` with the safe-column redirect for the weight load (the last block has 128 of 160 columns valid: warps 16..19 of block 68 are out of range - predicate, never branch out), every warp executing every `cp.async`/`cp_commit`/`cp_wait`/`__syncthreads()`, no early return, literal name `w4a16_gemm_kernel`, both interfaces, `m` unused.

## Why this is safe for the checker
The per-output arithmetic is untouched: same k order, same mma, same fp32 per-128-k fold, same fp16 rounding. Note that both the single-accumulator versions (rounds 1-8) and the `ga+gb` versions (rounds 9-12) pass, so the tolerance has slack; round 10's 1-ulp failure was a bug in that submission, not rounding. Still hand-trace lane 5 (gr=1, m=1): its `uint4` must come from `wsm + w*512 + 16` and its `b[0]` must be the pair of columns `colBase+1`, k = `16t+2..3`.

## Expected and what to verify
Shared traffic doubles (A fragments: 20 warps x 8 KB per chunk = 160 KB, ~1480 wavefronts per SM-chunk vs 800) - that is the accepted cost. Profile after the change: `Achieved Active Warps Per SM` ~20, `Issued Warp Per Scheduler` >= 0.4, `Elapsed Cycles` <= 2,200 per chunk (from 2,775), DRAM throughput >= 85 %, `dram__bytes_read.sum` unchanged ~23.8 MB, `registers_per_thread` <= 102, no spills. Target 27-29 us.

## PITFALLS
- 640 threads with >102 registers silently drops occupancy to a single 512-thread block or fails to launch: check the register count first.
- The warp -> weight-tile mapping (`ti = blockIdx.x*20 + w`) and the staging mapping must match exactly; a mismatch gives silently wrong columns.
- Keep the stage bookkeeping explicit (`% 3` for x, `& 3` for weights); hand-trace chunks 0, 1, 2 and 31 before submitting (rounds 6, 9 and 12 each lost submissions to stage-rotation slips).
- If mio_throttle becomes the top stall and the time does not improve, do not add more warps or tiles - report the profile numbers in your summary instead of iterating blindly.
