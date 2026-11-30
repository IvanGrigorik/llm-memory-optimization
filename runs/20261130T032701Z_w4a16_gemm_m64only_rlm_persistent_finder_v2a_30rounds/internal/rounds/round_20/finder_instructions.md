
GOAL: hide the A-fragment (`ldmatrix`) latency completely by giving it two steps of lookahead. Round 16 (the fastest kernel: 31.2 us profile / 47.1 us harness) stalls on `long_scoreboard` 2.11 of 13.15 warp-cycles per issued instruction even though the A fragment of the *current* step is prefetched one step ahead: the `ldm_x4` for step 2s+1 is issued immediately before the 4 mma that consume it, so each sub-batch exposes one full LDSM latency (~30 cycles) x 8 sub-batches x 2 chunks per pair. Round 19's copy stagger and round 18's ALU reorder changed nothing (19 even added 0.6M instructions and lost 4 us), so do NOT retry either: this round only deepens the fragment pipeline.

## The change: 4 fragment sets, 2 steps of lookahead

Round 16 holds `A0[4]` and `A1[4]`. Replace them with a 4-deep rotation `A[4][4]` (16 registers instead of 8; round 16 used 81 of the 102 cap, so ~89 expected - verify no spills) and issue each `ldm_x4` two k-steps before its use:

```
// pair prologue, after the first sub-batch's LDS.128/dequant:
ldm_x4(A[0], aboA + 0);            // k-step 0
ldm_x4(A[1], aboA + 32);           // k-step 1
ldm_x4(A[2], aboA + 64);           // k-step 2
// inside sub-batch s (steps 2s and 2s+1 use A[2s&3] and A[(2s+1)&3]):
ldm_x4(A[(2*s+3)&3], aboA + 32*(2*s+3));   // issued FIRST in the sub-batch (k-step 2s+3)
... the existing LDS.128 refill and dequant of sub-batch s+1 ...
4 mma with A[2s&3]                         // its fragment was loaded 2 steps ago
4 mma with A[(2s+1)&3]                     // likewise
```
Rules that make this exactly equivalent to round 16:
- Exactly one `ldm_x4` per k-step per warp: 16 per warp per pair, 160 per SM-chunk (verify in the profile).
- The k-step -> fragment-set mapping must be the same for every warp: set index = kstep & 3, k-step address = `aboA + 32*kstep` (chunk A) and `aboA + 256 + 32*kstep` (chunk B), exactly as now.
- Skip issuing for k-steps beyond 15 (the last sub-batch of chunk B has no successor); the trailing `ldm_x4` calls for k-steps 16 and 17 must not read past the 256-k x stage - clamp them (issue nothing when the computed k-step >= 16, which is a compile-time decision inside each expanded sub-batch).
- mma order, operands, folds (after sub-batch 3 into `ga`, after sub-batch 7 into `gb`), `deq_pair`, everything else stays byte-identical to round 16.

## Base = round 16 exactly (not 18, not 19)
Round 16's file is the fastest and has the least instruction overhead. Do not carry over round 18's half-sub-batch ALU interleave or round 19's per-warp staggered copies - revert to round 16 and change only the fragment pipeline.

## MUST STAY BIT-IDENTICAL
Same k order, same mma operands and order, same `deq_pair`, same `fmaf(sx, ga+gb, acc)` folds at the same positions, same `packed_w`/`packed_s` layouts and repack kernels, same tiling (32 rows x 160 cols, 640 threads, 20 warps = 2 row groups x 10 column groups, `grid(ceil(n/160), 2)` = 138 blocks), `xs[3][32][264]`, 4 x 10,240 B block-shared weight stages (91,648 B dynamic, `cudaFuncSetAttribute` kept), `cp_wait<0>`, one `cp_commit()` per pair, one `__syncthreads()` per pair, the 20-slot weight staging (one `cp.async` per thread, slot = warp, tile = `blockIdx.x*20 + warp` clamped), `okW = (colBase + 16 <= n)` with the safe-column redirect, every warp executing every `cp.async`/`cp_commit`/`cp_wait`/`__syncthreads()`, no early return, the literal kernel name `w4a16_gemm_kernel`, both interface signatures, `m` unused. Do not change any addition, multiplication or rounding, and do not change the pipeline depth, commit groups, stage counts or the copy placement.

## Verify and report
`long_scoreboard` <= 1.2 (from 2.11); `LDSM.16.M88.4` still 160 per SM-chunk; `HMMA` still 320 per SM-chunk; instructions per SM-chunk <= 3,554; `registers_per_thread` <= 102 with zero local-memory spills; `Elapsed Cycles` <= 73,000 (from 80,383); DRAM throughput >= 85 %; `dram__bytes_read.sum` ~22.7 MB. Target 29-30 us.

## PITFALLS
- Five of the last nine rounds lost a submission to a stage-rotation or arithmetic slip. Here the only risk is the fragment-set index: use `kstep & 3` everywhere and hand-trace k-steps 0, 1, 2, 3 and 14, 15 (which set is written, which is read) before submitting.
- The clamp at the end of chunk B is the most likely bug: an `ldm_x4` at k-step 16 or 17 reads past the 256-k x stage into the next stage and silently corrupts a neighbour's data.
- Keep `#pragma unroll 1` on the pair loop.
- If ptxas hoists the LDSMs back next to their consumers, report that in your summary rather than trying other reorderings.
