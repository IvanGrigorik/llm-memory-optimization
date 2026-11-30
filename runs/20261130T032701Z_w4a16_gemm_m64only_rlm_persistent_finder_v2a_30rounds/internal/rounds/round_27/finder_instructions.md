
GOAL: remove the last in-loop control overhead and the last redundant global work, without touching the schedule, the staging structure or the arithmetic. Base = round 26 (byte-identical to round 23, the fastest: 31.3-31.7 us profile / 46.02 us harness / 117.3x). Round 25 already showed that pure instruction trimming is worth little, so this round targets the two remaining *structural* bits of overhead that survive in the loop, both of which are provably safe: (1) the per-pair `gp + 1 < npair` guard and its predicate/branch machinery, and (2) the last pair, which still executes a full `cp_wait<0>()` + `__syncthreads()` although it stages nothing.

## Change 1: peel the last pair out of the loop

Replace `for (gp = 0; gp < npair; ++gp) { ... if (gp + 1 < npair) { copies } cp_commit(); ... }` with
```
#pragma unroll 1
for (int gp = 0; gp + 1 < npair; ++gp) {      // pairs 0 .. 14, copies ALWAYS issued
    cp_wait<0>();
    __syncthreads();
    issue_x(...); issue_w(...); issue_w(...); if (scopy) scale copy;   // no predicate
    cp_commit();
    ... unchanged pair body ...
}
// ---- peeled last pair (gp = npair - 1): no copies, no commit
cp_wait<0>();
__syncthreads();
... unchanged pair body, reading stage ((2*(npair-1))&3) and x stage ((npair-1)%3) ...
```
The peeled body must be the *same* code with the same stage offsets as the loop would compute for gp = npair-1 (`par = (npair-1)&1 = 1`), and it must not issue any `cp.async` and must not call `cp_commit()` (nothing would consume that group). Hand-trace: for npair = 16, the loop covers gp = 0..14 and the peeled pair is gp = 15 (chunks 30, 31; weight stages 30&3 = 2 and 31&3 = 3; x stage 15%3 = 0). Verify against the current code's expressions for gp = 15.

## Change 2: hoist the scale conversions out of the pair body's critical path

The four `__half22float2` conversions (8 instructions per pair per warp) currently sit between the barrier and the first sub-batch. Move them to immediately after `cp_commit()` (they depend only on shared data already staged, and on the stage offset) so they are off the dependency chain of the first `ldm_x4`. No other change; the same values, the same registers.

## MUST STAY BIT-IDENTICAL
Everything else from round 26/23: 640 threads / 20 warps (2 row groups x 10 column groups), `grid(ceil(n/160), 2)` = 138 blocks, 32 rows x 160 columns per block, 16 rows x 16 columns per warp, `xs[3][32][264]`, the 4 x 10,240 B block-shared weight stages, the 1,280 B shared scale stage (DYN = 92,928, `cudaFuncSetAttribute` kept), the sub-batch macros with their exact load/dequant/ldm_x4/mma order, `deq_pair` (with its `sub.f16x2`), the `fmaf(sx, ga+gb, acc)` folds and their positions, the scale `LDS` read, the epilogue, `okW = (colBase + 16 <= n)` with the safe-column redirect, one `cp_commit()` per pair, every warp executing every `cp_commit`/`cp_wait`/`__syncthreads()`, no early return, the literal kernel name `w4a16_gemm_kernel`, both interface signatures, `m` unused, the repack kernels. Do not change the pipeline depth, the stage counts, the wait level, the copy placement, the tiling, or any addition/multiplication/rounding (rounds 17, 19, 21, 24 each lost 2-6 us by touching those, and round 26 lost a submission to a numeric change).

## Verify and report
Instructions per SM-chunk <= 3,380 (from 3,417); `LDSM` 160, `HMMA` 320, `LDS.128` 160, `LDS` 40, `HADD2` 640 per SM-chunk unchanged (if `HADD2` moves, something else changed); `registers_per_thread` <= 102 with zero spills; `Elapsed Cycles` <= 79,000; DRAM throughput >= 83 %; `dram__bytes_read.sum` ~22.7 MB; the harness time must not regress. Target 31.0 us or better - if the profile shows no change, say so plainly in your summary; the champion (round 26 = round 23) is preserved either way.

## PITFALLS
- The peeled pair is the most likely bug: it must use the exact stage offsets of gp = 15, must not commit, and must not fall through into the epilogue with a wrong `par`. Print or reason the offsets for gp = 15 explicitly before submitting.
- Do not peel more than one pair and do not unroll the loop further (I-cache, and round 16's `#pragma unroll 1` exists for that reason).
- Do not "improve" anything else while you are in this file: every previous attempt to change the staging structure in the last ten rounds regressed.
- If the peeled version fails correctness, revert to round 26 verbatim rather than debugging the peel.
