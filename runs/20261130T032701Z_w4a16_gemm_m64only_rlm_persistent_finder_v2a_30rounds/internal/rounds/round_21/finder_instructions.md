
GOAL: deepen the weight-word (B fragment) prefetch from 1 to 2 sub-batches, so the `LDS.128` result is never consumed soon after it is issued. Base = round 20 (round 16 + the 2-step A-fragment pipeline). Round 20 profiles at 31.42 us / 81,433 cycles: DRAM 83.1 %, ALU 32 %, LSU 38 %, tensor 27 %, IPC 1.50, 19.9 warps, 15,692,496 instructions. Stalls per 13.2 warp-cycles: math_pipe_throttle 4.86, **long_scoreboard 1.89**, **mio_throttle 1.77**, barrier 1.16, wait 1.09. The A fragments are already 2 k-steps ahead (round 20), but the weight `uint4` for sub-batch s+1 is loaded *inside* sub-batch s and its 8 `deq_pair` run in the very next sub-batch, so one LDS.128 latency is still exposed every sub-batch. That is the only remaining load-latency exposure in the loop; deepen it by one more sub-batch. This is pure load hoisting - no arithmetic, no pipeline depth, no stage, no commit/wait change.

## The change (confined to the pair body)

Currently (round 20 shape): inside sub-batch s the macro issues `LDS.128` of the uint4 pair for sub-batch s+1 (`wp0/wp1` <-> `wq0/wq1` alternate), then dequantises s+1 into one named set while the mma of s consume the other set.

Make it 2 sub-batches ahead with three alternating named pairs instead of two:
```
uint4 w0a, w0b, w1a, w1b, w2a, w2b;      // 3 pairs x (2 n-tiles) x 4 words = 24 registers
// pair prologue: LDS.128 for sub-batch 0 -> pair0, for sub-batch 1 -> pair1,
//                dequant sub-batch 0 -> set P
for sub-batch s = 0..7 (compile-time constant, macro-expanded):
    LDS.128 of sub-batch s+2 into the free pair (pair[(s+2)%3])       // FIRST statement
    dequant of sub-batch s+1 into the free named set (set Q)          // 8 deq_pair
    ldm_x4 A for k-step 2s+3 (round 20's position)
    4 mma of k-step 2s   (set P)
    ldm_x4 A for k-step 2s+4 (round 20's position, skipped when out of range)
    4 mma of k-step 2s+1 (set P's second half)
    rotate the named variables: P<->Q, pair[(s)%3]<->... (use explicit literal names per expansion,
    do NOT index an array - round 14 showed array indexing costs ~700 extra LOP3)
```
Requirements that make it exactly equivalent to round 20:
- Exactly 16 `LDS.128` per warp per pair (4 per chunk per n-tile, i.e. 8 per warp-chunk: verify `LDS.128` per SM-chunk stays 160). No load may be duplicated or dropped: sub-batches 0 and 1 are loaded in the pair prologue, sub-batch s+2 at sub-batch s, and the last two sub-batches (6, 7) load nothing.
- Every `deq_pair` still reads exactly the same word of the same k-step (same tile, same lane shift `4*mi`), and every mma still consumes the same fragment: only the *distance* between the load and its use changes.
- Sub-batch 0 is dequantised in the pair prologue as now; the folds stay after sub-batch 3 (into `ga`) and after sub-batch 7 (into `gb`).
- Registers: +16 (24 words of weight instead of 8... net +16 vs round 20's 2-pair ring). Round 20 used 81 of the 102 cap, so expect ~97. **Verify `registers_per_thread` <= 102 with zero local-memory spills**; if it spills, keep the 2-ahead depth but drop the `ga`/`gb` split to a single `gacc` (fold `fmaf(sx, gacc, acc)`) to free 24 registers.

## MUST STAY IDENTICAL to round 20
Same k order, same mma operands and order, same `deq_pair`, same folds and fold positions, same `packed_w`/`packed_s` layouts and repack kernels, same tiling (32 rows x 160 columns per block, 640 threads, 20 warps = 2 row groups x 10 column groups, `grid(ceil(n/160), 2)` = 138 blocks), `xs[3][32][264]`, 4 x 10,240 B block-shared weight stages (91,648 B dynamic, `cudaFuncSetAttribute` kept), `cp_wait<0>`, one `cp_commit()` per pair, one `__syncthreads()` per pair, the 20-slot weight staging (one `cp.async` per thread, slot = warp, tile = `blockIdx.x*20 + warp` clamped), round 20's A-fragment 4-set pipeline, `okW = (colBase + 16 <= n)` with the safe-column redirect, every warp executing every `cp.async`/`cp_commit`/`cp_wait`/`__syncthreads()`, no early return, the literal kernel name `w4a16_gemm_kernel`, both interface signatures, `m` unused. Do not touch the copy placement, the stage arithmetic, the commit groups or the wait level (round 17 and 19 each lost 4 us doing that).

## Verify and report
`long_scoreboard` <= 1.2; `mio_throttle` <= 1.3; instructions per SM-chunk unchanged (~3,554); `LDS.128` 160 and `LDSM` 160 and `HMMA` 320 per SM-chunk; `registers_per_thread` <= 102, zero spills; `Elapsed Cycles` <= 77,000 (from 81,433); DRAM throughput >= 84 %; `dram__bytes_read.sum` ~22.7 MB. Target 30.5-31 us.

## PITFALLS
- Five of the last ten rounds lost a submission to an arithmetic or stage slip. Here the only risk is the load/dequant distance: hand-trace sub-batches 0, 1, 2, 6, 7 and confirm (a) each sub-batch's words are loaded exactly once, (b) sub-batch 6 and 7 load nothing, (c) no read happens before its load within the pair.
- Use literal variable names per macro expansion; never index an array with `s % 3` (round 14 measured ~700 extra LOP3 from exactly that).
- Keep `#pragma unroll 1` on the pair loop.
- If the extra registers push you over 102, prefer dropping the `ga`/`gb` split over reducing the prefetch depth, and say so in your summary.
