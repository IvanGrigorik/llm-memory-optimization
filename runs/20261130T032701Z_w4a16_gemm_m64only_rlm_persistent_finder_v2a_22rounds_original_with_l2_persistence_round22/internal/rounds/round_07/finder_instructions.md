
GOAL: keep round 5's cheap inner loop but double the warps per SM. Round 5 (36.3 us, 88.9k cycles) issues only 0.20 warp-instructions per scheduler-cycle: 10 warps/SM, `Warp Cycles Per Issued Instruction` 11.47, stalls math_pipe_throttle 4.04, barrier 2.11, wait 1.48, long_scoreboard 1.02. No pipe is saturated (ALU 15.7 %, LSU 27 %, L1 34.5 %, tensor 24.6 %, DRAM 72 %), so the kernel is latency-bound with too few warps. Round 4 had 20 warps (0.34 issue per scheduler) but paid 1.7x the instructions because its warps had only 1 m-tile. Round 6's two 5-warp blocks per SM made things worse by duplicating the 32-row x tile in L2 (L2 sectors 3.23M -> 4.92M, DRAM 72 % -> 64 %). Fix: **round 4's launch geometry (640 threads, 32 rows x 160 cols, 138 blocks) with round 5's per-warp cost** - each warp owns 32 rows x 8 columns instead of 32 rows x 16 columns, i.e. 2 m-tiles x 1 n-tile, so 20 warps per SM, the same dequant per mma (3 instructions), the same L2 traffic (35 MB of x + 44 MB of weights), and no duplicated x staging.

## 1. prepare_w4a16_weights: UNCHANGED
Keep round 5's 16 B layout `((gg*ntiles + ti)*512) + t2*128 + gr*16`, the nibble-pair interleave and `packed_s[gg*n + c]` exactly. Do not touch the repack kernels: with 160 columns per block, one chunk is 20 tiles x 512 B = 10 KB contiguous, which is exactly what the new staging needs.

## 2. Main kernel: 640 threads, 20 warps, warp = 32 rows x 8 columns

Launch unchanged: `grid(ceil(n/160), 2)` = 138 blocks, `blockDim = 640`, `__launch_bounds__(640, 1)`.
Block tile unchanged: rows `32*blockIdx.y` .. +31, columns `blockIdx.x*160` .. +159.
Warp mapping (the change): `w = threadIdx.x>>5` (0..19), `colBase = blockIdx.x*160 + 8*w`; the warp covers rows 0..31 of the block (2 m-tiles) and its 8 columns (1 n-tile).
Registers: `float acc[2][4], gacc[2][4]`, `uint a[2][4]`, `uint4 q` -> ~50 registers, so `__launch_bounds__(640,1)` is comfortable.
Inner loop per k-step (8 per 128-k chunk), unchanged helpers:
```
uint4 q = *(const uint4*)(ws + stage*WB + w*512 + (t>>1)*128 + gr*16);
uint w0 = (t&1) ? q.z : q.x, w1 = (t&1) ? q.w : q.y;
b[0] = deq_pair(w0 >> (4*m)); b[1] = deq_pair(w1 >> (4*m));
ldm_x4(a[0], ab0 + bo + 32*t);      // rows 0..15 of the block
ldm_x4(a[1], ab1 + bo + 32*t);      // rows 16..31
mma16816(gacc[0], a[0], b);
mma16816(gacc[1], a[1], b);
```
Warp w's weight tile is tile index `blockIdx.x*20 + w`, i.e. slot `w` inside the block's 10 KB chunk, so the shared offset is `stage*WB + w*512 + (t>>1)*128 + gr*16`. 8 distinct 16 B values per warp = 1 wavefront, same as round 5.
`deq_pair`, the mma/fragment conventions, the fp32 per-128-k scale fold (8 `fmaf` per warp-chunk now), the epilogue mapping (`c0/c1` -> row gr, `c2/c3` -> row gr+8, columns `colBase + 2m` for the single n-tile) and the ldmatrix addresses stay exactly as in round 5.

## 3. Staging: one 16 B copy per thread for weights

- weights: exactly 640 x 16 B per chunk, `ti = blockIdx.x*20 + (tid>>5)` (clamped with `min(..., ntiles-1)`), source `packed_w + ((size_t)gg*ntiles + ti)*512 + (tid&31)*16`, dest `wsm + stage*WB + (tid>>5)*512 + (tid&31)*16`. No loop, no stride.
- x: unchanged, 512 x 16 B per chunk, `if (tid < 512)` (threads 512..639 only issue the commit).
- Keep round 5's 4 stages for x and 4 for weights (34.8 KB + 40.9 KB = 75.7 KB, one block per SM, keep the existing `cudaFuncSetAttribute` opt-in), `cp_wait<2>` + one `cp_commit` per chunk + `__syncthreads()` at the top of the chunk, prologue filling 3 chunks.

## Keep unchanged
`deq_pair`, mma/fragment conventions, epilogue, `packed_s`, the literal kernel name `w4a16_gemm_kernel`, both interface signatures, `m` unused, `okW = (colBase + 8 <= n)` with the safe-column redirect for the weight load, and the rule that every warp executes every `cp.async`/`cp_commit`/`cp_wait`/`__syncthreads()` and never returns early. Last block: n = 11008 = 68*160 + 128, so warps 16..19 of block 68 are out of range - predicate, never branch out.

Expected: same instructions per mma as round 5 (3), 20 warps per SM instead of 10, so issue efficiency ~0.20 -> 0.3+; per-chunk DRAM demand per SM is unchanged (5 KB), so the target is 27-31 us (1.2-1.35x over round 5). Check in the profile: `Achieved Active Warps Per SM` ~20, `Issued Warp Per Scheduler` >= 0.3, `registers_per_thread` <= 100 with no spills, DRAM throughput above 72 %.

## PITFALLS
- Round 6's lesson: do not split into more blocks per SM. Two blocks duplicated the x tile in L2 (sectors +52 %) and cost 4.5 us. One block of 640 threads keeps x staged once.
- The warp -> weight-tile mapping must be `tile = blockIdx.x*20 + w` and the staging `tile = blockIdx.x*20 + (tid>>5)`; these must agree or warps read another warp's columns (silently wrong results).
- Warps 16..19 of the last block must still run the full cp.async/commit/wait/barrier sequence; only the weight load and the epilogue are predicated.
- Do not change the x shared shape (`xs[STAGES][32][136]`) or the ldmatrix row mapping: the two m-tiles are rows 0..15 and 16..31 of the same tile, addresses 16*136*2 bytes apart.
- Do not multiply fp16 weights by the scale; keep `acc`/`gacc` zeroed before the k loop and `"+f"` on all four mma operands.
- Do not "optimize" by giving a warp 2 n-tiles again: that is round 5 (10 warps, 36.3 us) and it is the design being replaced.
