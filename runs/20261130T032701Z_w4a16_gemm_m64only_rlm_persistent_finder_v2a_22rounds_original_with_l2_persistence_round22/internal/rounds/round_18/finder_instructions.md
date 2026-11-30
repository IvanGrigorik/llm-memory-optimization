
GOAL: one narrowly scoped change on round 16 - interleave the dequant ALU with the mma at half-sub-batch granularity. Round 16 (the fastest kernel, 31.23 us profile / 47.1 us harness) is limited by bursts, not by any pipe: DRAM 83.7 %, ALU 32 %, LSU 38 %, tensor 27 %, IPC 1.51, 20 warps, and the top stall is math_pipe_throttle 4.77 of 13.15 warp-cycles per issued instruction, ahead of long_scoreboard 2.11, mio_throttle 1.78, barrier 1.11, wait 1.09. Do NOT repeat round 17: it went to 6 weight stages with 2 commit groups per pair and regressed to 35.8 us (DRAM 73 %, barrier 1.62) - the deeper pipeline is not the answer, and it must not be reintroduced.

## The only change: split each sub-batch's dequant into two halves and place them between the mma groups

Round 16's sub-batch body is [LDS.128 of s+2] -> [all 8 `deq_pair` of s+1] -> [ldm A0, 4 mma, ldm A1, 4 mma]. So 24 consecutive ALU instructions (8 SHF + 8 LOP3 + 8 HADD2) sit in one block and all 20 warps hit the ALU pipe at the same phase. Reorder to:

```
// inside sub-batch s (identical instructions, only the order changes)
LDS.128 of s+2 (uint4 pair)            // unchanged, first
ldm_x4 A0 for step 2s
deq_pair x4 of s+1  -> first half  (nt=0's two k-steps: 4 deq_pair = 12 ALU instructions)
mma x4 for step 2s  (G[0][0], G[0][1], G[1][0], G[1][1] with A0 and the B set of sub-batch s)
ldm_x4 A1 for step 2s+1
deq_pair x4 of s+1  -> second half (nt=1's two k-steps: 4 deq_pair = 12 ALU instructions)
mma x4 for step 2s+1 (with A1 and the second half of sub-batch s's B set)
```
Every instruction is one that round 16 already issues: 1 LDS.128 pair, 2 `ldm_x4`, 8 `deq_pair`, 8 `mma` per sub-batch. Only the *positions* move. Sub-batch 0 still decodes in the pair prologue; sub-batches 6 and 7 remain the tails with no refill / no dequant; the fold points stay exactly after sub-batch 3 (into `ga`) and after sub-batch 7 (into `gb`).

## Why this cannot break correctness
No arithmetic changes: the same `deq_pair` on the same words, the same mma operands, the same operand order, the same folds, the same stage indices, the same copies. Reordering independent loads and math does not change any sum.

## MUST STAY IDENTICAL
Round 16 verbatim everywhere else: 640 threads / 20 warps (2 row groups x 10 column groups), `grid(ceil(n/160), 2)` = 138 blocks, 32 rows x 160 columns per block, 16-column warp tiles, `xs[3][32][264]` (3 stages of 256 k = 50,688 B), **4** weight stages of 10,240 B = 40,960 B, DYN = 91,648 B with the `cudaFuncSetAttribute` opt-in, `cp_wait<0>` with **one** `cp_commit()` per pair, one `__syncthreads()` per pair, the block-shared 20-slot weight staging (one `cp.async` per thread, slot = warp, tile = `blockIdx.x*20 + warp` clamped), the 2 x `cp.async` per staging thread, `packed_w`/`packed_s` layouts and repack kernels, `deq_pair`, `mma16816`, the epilogue and `okW = (colBase + 16 <= n)` with the safe-column redirect, every warp executing every `cp.async`/`cp_commit`/`cp_wait`/`__syncthreads()`, no early return, the literal kernel name `w4a16_gemm_kernel`, both interface signatures, `m` unused.

## Verify and report these numbers
`registers_per_thread` <= 102 with zero local-memory spills; instructions per SM-chunk <= 3,554 (must not grow); `LDSM.16.M88.4` still 160/SM-chunk and `HMMA` still 320/SM-chunk; math_pipe_throttle <= 4.0; DRAM throughput >= 85 %; `dram__bytes_read.sum` ~22.7 MB; `Elapsed Cycles` <= 78,000 (from 80,383). Target 29-30 us.

## PITFALLS
- Do not change the pipeline depth, the number of commit groups, the wait level or the stage counts. Round 17 tried that and lost 4.5 us. If you find yourself editing the prologue or the stage arithmetic, stop.
- The last four rounds lost five submissions to stage-rotation and arithmetic slips while restructuring this loop: this round must touch only the statement order inside the sub-batch macro expansion. Diff against round 16 and confirm that the only differences are line moves.
- Keep `#pragma unroll 1` on the pair loop.
- If the compiler re-orders the code back into a burst (check the SASS ordering of LOP3/HADD2 versus HMMA), report that in your summary instead of trying other reorderings.
