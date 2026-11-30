
GOAL: keep round 13's 20 warps but halve the A-fragment shared traffic. Round 13 (fastest, 48.13 us on the harness clock) profiles at 34.6 us / 89.3k cycles: `mio_throttle` is now the TOP stall at 6.36 of 19.42 warp-cycles per issued instruction, then math_pipe_throttle 5.37, barrier 1.95, wait 1.40; L1/TEX 59.6 % (vs 35 % at 10 warps), shared-load wavefronts 6.36M and LDSM instructions 1.41M - both exactly double round 11's. Cause: an 8-column warp needs one `ldmatrix.x4` per k-step for each of its 2 m-tiles and feeds only 2 mma from them (1 LDSM per mma), whereas a 16-column warp feeds 2 mma per m-tile from the same LDSM (0.5 LDSM per mma). Round 13 bought warps by doubling the shared pipe, and the shared pipe is now the limit. Give each warp 16 columns and 16 rows instead (2 row groups x 10 column groups = the 20-warp block, same 32 rows x 160 columns), which halves LDSM to round 11's level while keeping 20 warps.

## The change: warp = 16 rows x 16 columns

`grid(ceil(n/160), 2)` = 138 blocks unchanged, `blockDim = 640`, `__launch_bounds__(640, 1)`, hard register cap 102/thread (verify: 640 x 102 = 65,280 <= 65,536, zero spills).
```
const int w  = threadIdx.x >> 5;        // 0..19
const int rh = (w >= 10);               // row group
const int wg = w - 10 * rh;             // column group 0..9
rowB    = blockIdx.y * 32;              // block's first row (unchanged)
row0    = rowB + 16 * rh;               // this warp's first row (16 rows)
colBase = blockIdx.x * 160 + 16 * wg;   // this warp's first column (16 columns = 2 n-tiles)
```
Warp tile = 1 m-tile (16 rows) x 2 n-tiles (16 columns). Per k-step: **1** `ldm_x4` + 4 `deq_pair` (2 n-tiles x 2 words) + **2** `mma`. Per 128-k chunk: 8 LDSM, 8 `LDS.128` (uint4 weight reads), 32 `deq_pair`, 16 mma.
Registers: `float acc[2][4], ga[2][4], gb[2][4]` (24), A double buffer 2 x uint4 (8), weight ring 2 x uint4 per n-tile (16) -> ~70-85.
`ldm_x4` address: `ab = smem_u32(&xs[0][16*rh + lrow][lcol])`, advanced by `32*t` per k-step (no second 16-row offset anymore).
Weight read per n-tile: `uint4 q = *(const uint4*)(ws + (2*wg + nt)*512 + (t>>1)*128 + gr*16);`, then `w0 = (t&1)?q.z:q.x, w1 = (t&1)?q.w:q.y; b[0]=deq_pair(w0>>sh); b[1]=deq_pair(w1>>sh);` - one b per n-tile, 2 mma (`mma16816(ga[0], a, b[0]); mma16816(ga[1], a, b[1]);`).

## Weight staging: one cp.async per thread, exactly 640 x 16 B
The block's 20 tiles are shared by the two row groups, so **the same 20 slots are read by two warps each** - stage them once:
```
ti  = min(blockIdx.x*20 + (tid>>5), ntiles-1);       // tile for this thread
dst = wsm + stage*10240 + (tid>>5)*512 + (tid&31)*16;
src = packed_w + ((size_t)gg*ntiles + ti)*512 + (tid&31)*16;
```
Warp `w` reads slots `2*wg` and `2*wg + 1`. Staging slot and read slot must agree exactly - hand-trace it.

## Everything else stays bit-identical
x staging unchanged (threads 0..511 copy 2 fixed 16 B items, threads 512..639 only commit; `xs[3][32][264]`, 256-k units, barrier only on even chunks), 4 x 10,240 B weight stages, 91,648 B dynamic shared, `cudaFuncSetAttribute` kept, `cp_wait<1>`, one `cp_commit` per chunk, `__syncwarp()` before the mid-pair weight-stage reuse, round 12's A double buffer (each LDSM issued once), the 4-k-step dequant batch, `deq_pair`, the fragment conventions, the fp32 per-128-k fold `fmaf(sx, ga+gb, acc)`, the epilogue (`c0/c1` -> row gr, `c2/c3` -> row gr+8, columns `colBase + 8*nt + 2m`), `okW = (colBase + 16 <= n)` with the safe-column redirect (last block: n = 11008 = 68*160 + 128, so `wg` 0..7 valid, `wg` 8, 9 out of range - predicate, never branch out), every warp executing every `cp.async`/`cp_commit`/`cp_wait`/`__syncthreads()`, no early return, literal name `w4a16_gemm_kernel`, both interfaces, `m` unused.

## Accepted trade-off (state it in your summary)
Dequant ALU doubles: each column is now decoded by 2 warps (one per row group) instead of 1, so per SM-chunk the dequant goes 960 -> 1920 instructions and the L1 shared-load wavefronts go 1440 -> 800. That is the intended exchange: `mio_throttle` 6.36 and L1 59.6 % are the binding constraint, ALU is at ~18 %.

## Expected / how to verify
`mio_throttle` should fall to ~2, L1/TEX to ~33 %, `smsp__inst_executed.sum` up ~15 % (to ~13.5M), `Achieved Active Warps Per SM` ~20, `registers_per_thread` <= 102, no spills, DRAM throughput >= 80 %, `dram__bytes_read.sum` unchanged ~23.8 MB. Target <= 2,400 cycles per chunk (from 2,870), i.e. 28-30 us.

## PITFALLS
- Do not change the arithmetic: same k order, same mma operands, same fold. Rounds 10 and 12 each lost a submission to an unintended numeric change.
- The two row groups read the SAME weight slots - if you stage 40 slots (one per warp) instead of 20, warps 10..19 read garbage.
- Keep the stage bookkeeping explicit (`% 3` for x, `& 3` for weights); hand-trace chunks 0, 1, 2 and 31.
- If `registers_per_thread` exceeds 102 the launch silently loses the second half of the block's warps: check it before anything else.
- If after this change `math_pipe_throttle` becomes the top stall and the time does not improve, report the profile numbers in your summary rather than iterating further this round.
