
GOAL: keep the DRAM pipe busy all the time by prefetching weights TWO pairs ahead. Round 16 profiles at 31.23 us / 80,383 cycles, DRAM 83.7 % (22.68 MB read - the floor is 24.7 us at ~910 GB/s), ALU 32 %, LSU 38 %, tensor 27 %, IPC 1.51, 20 warps. Stalls: math_pipe_throttle 4.77, long_scoreboard 2.11, mio_throttle 1.78, barrier 1.11, wait 1.09 per 13.15 warp-cycles. The kernel is not compute-bound: DRAM sits 16 % idle because each pair issues its whole 10 KB of weight copies in one burst at the top of the pair and then computes for ~5,000 cycles, so the memory system drains and idles. Prefetch weights two pairs ahead (6 stages) and let one copy group stay outstanding (`cp_wait<1>`), so requests are always queued.

## Shared memory: 6 weight stages, 2 x stages (fits the 100 KB opt-in)

- weights: `6 * 10,240 = 61,440 B` (stages 0..5, one 128-k chunk each, same 20 block-shared slots of 512 B per stage as round 16)
- x: `2` stages of a 256-k unit: `__half xs[2][32][264]` = 33,792 B (row stride 264 halves unchanged, so ldmatrix stays conflict-free and every cp.async destination stays 16-B aligned)
- total 95,232 B + 1,024 driver = 96,256 <= 100,352: one block per SM, keep the `cudaFuncSetAttribute(..., 95232)` opt-in.

## Pipeline discipline (hand-trace this before you submit)

`p` = pair index 0..15; pair p covers chunks 2p and 2p+1.
- Read: weights from stages `(2p) % 6` and `(2p+1) % 6`; x from stage `p % 2` at half offsets 0 (chunk 2p) and 128 (chunk 2p+1).
- Write at pair p: weights for pair p+2 into stages `(2p+4) % 6` and `(2p+5) % 6`; x for pair p+1 into stage `(p+1) % 2`.
- Two commit groups per pair, in this order: **first** the x copy, **then** the weight copies. Then `cp_wait<1>()` at the top of the next pair guarantees the older of the two pending groups (the x of that pair) is complete, and the weight group of that pair (committed one pair earlier) is complete as well.
- Sequence per pair: `cp_wait<1>(); __syncthreads();` -> issue x(p+1) -> `cp_commit();` -> issue weights(p+2) -> `cp_commit();` -> compute chunks 2p and 2p+1 with the existing 8 sub-batch macros and the two folds.
- Prologue (guarded by `p + k < npair` style predicates that are evaluated once, outside the loop if you can): issue x(0) + commit, weights(0) + commit, x(1) + commit, weights(1) + commit, weights(2) + commit - five commits, so that pair 0 starts with the correct pending count (2 pending: x(1), weights(2)).
- `__syncthreads()` exactly once per pair (as in round 16). The x stage written for pair p+1 is the one last read at pair p-1, and the pair barrier is what makes that safe; the weight stages written for pair p+2 were last read at pair p-4 (6 stages = 3 pairs of slack), also covered.

## MUST STAY BIT-IDENTICAL
Same k order, same mma operands, same `deq_pair`, same `fmaf(sx, ga+gb, acc)` folds at the same positions, same `packed_w`/`packed_s` layouts and same repack kernels, same tiling (32 rows x 160 cols, 640 threads, 20 warps = 2 row groups x 10 column groups, grid(ceil(n/160), 2) = 138 blocks), same sub-batch macros and register dataflow, `okW = (colBase + 16 <= n)` with the safe-column redirect, every warp executing every `cp.async`/`cp_commit`/`cp_wait`/`__syncthreads()`, no early return, the literal kernel name `w4a16_gemm_kernel`, both interface signatures, `m` unused. Do not touch the copy bodies (the 2 x `cp.async` per staging thread, 1 weight `cp.async` per thread) - only which stage they write and when they are issued.

## Verify and report
`dram__bytes_read.sum` must stay ~22.7 MB, DRAM throughput >= 88 %, `wait` stall <= 0.6, `Elapsed Cycles` <= 76,000 (from 80,383), instructions unchanged at ~15.69M, `registers_per_thread` <= 102, zero spills, `LDSM.16.M88.4` still 160 per SM-chunk, `HMMA` still 320 per SM-chunk. Target 29-30 us.

## PITFALLS
- Three of the last seven rounds lost a submission to a stage-rotation slip (rounds 6, 9, 12) or an arithmetic slip (10, 12). Change nothing but the stage indices, the commit/wait sequence and the shared-memory sizes. Hand-trace p = 0, 1, 2 and p = 14, 15 (which stages are read, which are written, how many groups are pending).
- 95,232 B must be requested at launch and via `cudaFuncSetAttribute`; if the launch fails with "too much shared memory" the attribute value was not updated.
- Do not prefetch x two pairs ahead: with only 2 x stages, writing the stage that pair p is reading corrupts it. x stays one pair ahead.
- Keep the two commit groups per pair in the order x-then-weights; `cp_wait<1>` depends on that order.
- If `wait` does not fall and the time does not improve, report the profile numbers instead of iterating further.
