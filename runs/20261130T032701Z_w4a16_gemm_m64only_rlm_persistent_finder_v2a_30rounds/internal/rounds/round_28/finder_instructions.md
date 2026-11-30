
GOAL: two safe instruction cuts on the champion, no schedule change. Base = round 27 (round 23/26 design, the fastest: 32.1 us profile / 45.81 us harness). Round 27 profiles at 80,877 cycles, 3,484 instructions per SM per 128-k chunk, stalls math_pipe_throttle 5.30 (top, 40 %), mio_throttle 1.85, barrier 1.54, long_scoreboard 1.06, wait 0.82; DRAM 81.4 % at the compulsory 22.69 MB. Two blocks of instructions are still pure overhead and can be removed without moving any load, dequant or mma.

## Change 1: no accumulator zeroing - let the first mma of each chunk write with C = 0

Today every fold does `G[nt][i] = 0.f` for the 8 accumulators (8 instructions per warp per chunk, 160 per SM-chunk). Remove that by emitting the FIRST mma of each chunk with an explicit all-zero C operand instead of the accumulator:
```
// first k-step of a chunk: d = a*b + 0   (ptxas folds the zeros to RZ)
asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
             : "=f"(G[nt][0]), "=f"(G[nt][1]), "=f"(G[nt][2]), "=f"(G[nt][3])
             : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]),
               "f"(0.f));
```
Use a separate helper (`mma16816_init`) only for k-step 0 of each chunk, keep the existing `mma16816` (with `"+f"`) for k-steps 1..7, and DELETE the 8 `= 0.f` stores at the end of both folds. The arithmetic is unchanged: the chunk's accumulator starts at zero either way (same values, same order of accumulation - the first mma's product is added to 0 in both versions).

## Change 2: unroll the pair loop by 2 so stage parity is compile-time

npair = k/256 = 16. Restructure as
```
int gp = 0;
#pragma unroll 1
for (; gp + 2 < npair; gp += 2) {          // 7 iterations, pairs 0..13, copies always issued
    W4_PAIR_COMPUTE(gp,   0);              // par = 0 as a literal
    W4_PAIR_COMPUTE(gp+1, 1);              // par = 1 as a literal
}
for (; gp < npair; ++gp) {                 // tail: pairs 14, 15
    W4_PAIR_COMPUTE_TAIL(gp, gp & 1, gp + 1 < npair);
}
```
with `W4_PAIR_COMPUTE(g, PAR)` = the exact body you have now, but with `PAR` a literal (so every `par ? wdN : wdM` and every scale-stage select folds to a constant), the copies issued unconditionally, and one `cp_commit()`; `W4_PAIR_COMPUTE_TAIL` is the same body with the copies under the `gp + 1 < npair` guard and the commit unconditional (exactly as round 27 has it). Keep `#pragma unroll 1` on both loops. For npair = 16 this covers pairs 0..13 in the main loop and 14, 15 in the tail; for any other npair the tail loop still handles 0-2 pairs correctly, so the code stays general.

## MUST STAY BIT-IDENTICAL
Everything else from round 27: 640 threads / 20 warps (2 row groups x 10 column groups), `grid(ceil(n/160), 2)` = 138 blocks, 32 rows x 160 columns per block, 16 rows x 16 columns per warp, `xs[3][32][264]`, the 4 x 10,240 B block-shared weight stages, the 1,280 B shared scale stage (DYN = 92,928, `cudaFuncSetAttribute` kept), the sub-batch macros with their exact load/dequant/ldm_x4/mma order, `deq_pair` (with its `sub.f16x2`), the `fmaf(sx, ga+gb, acc)` folds and their positions, the scale `LDS` read, the epilogue, `okW = (colBase + 16 <= n)` with the safe-column redirect, one `cp_commit()` per pair, one `__syncthreads()` per pair, `cp_wait<0>`, every warp executing every `cp_commit`/`cp_wait`/`__syncthreads()`, no early return, the literal kernel name `w4a16_gemm_kernel`, both interface signatures, `m` unused, the repack kernels. Do not change the tiling, the pipeline depth, the stage counts, the copy placement, the wait level, or any addition/multiplication/rounding (rounds 17, 19, 21, 24 regressed doing that; round 26 lost a submission to a numeric change).

## Verify and report
Instructions per SM-chunk <= 3,350 (from 3,484); the `= 0.f` zeroing gone from the SASS (`HMMA` count must stay 320 per SM-chunk, and the first of each chunk's 8 must read RZ); `LDSM` 160, `LDS.128` 160, `LDS` 40, `HADD2` 640 per SM-chunk unchanged; `registers_per_thread` <= 102 with zero spills; `Elapsed Cycles` <= 79,000; DRAM throughput >= 82 %; `dram__bytes_read.sum` ~22.7 MB. Target 31.5 us or better.

## PITFALLS
- The `mma16816_init` form must write ALL FOUR accumulator registers with `"=f"` (not `"+f"`), and it must be used exactly once per chunk per (mt, nt) - at k-step 0. If it is used at any other k-step, that k-step's history is discarded and the result is silently wrong.
- Removing the zeroing is only valid if no other code reads `G` before that first mma. Check the fold order: chunk A's `ga` is folded at sub-batch 3 and chunk B's `gb` at sub-batch 7, so each set is initialised by its own first mma before any read ✓ - confirm this in the final code.
- The unroll-by-2 must not duplicate or drop a `cp_commit()`: exactly one per pair, 16 per launch, and the peeled last pair must issue none.
- If the tail loop's `par` handling is not identical to round 27 for gp = 14, 15, correctness breaks; hand-trace those two pairs.
- If anything fails, revert to round 27 verbatim rather than patching.
