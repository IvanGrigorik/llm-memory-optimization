
GOAL: raise IPC by spreading the ALU bursts and deleting the last block of address overhead. Round 15 profiles at 31.78 us / 78,337 cycles, IPC 1.56 of 4, 19.8 warps active, DRAM 82.2 % (22.68 MB = the floor), ALU pipe 33 %, fp16-FMA 12 %, tensor 28 %. Per SM per 128-k chunk it issues 3,554 instructions (exact unique-address count): LOP3 717, SHF 650, HADD2 640, HMMA 320, LDSM 160, FFMA 160, LDS.128 160, HADD2.F32 80, then ~600 of address/loop work (IMAD.WIDE 46, IMAD 46, IADD3 45, UIADD3 40, UMOV 32, `T` 30, 99 unlabelled). The stall mix is math_pipe_throttle 4.79 + long_scoreboard 2.10 + mio_throttle 1.77 + wait 1.09 + barrier 1.07 per 13.12 warp-cycles. The dequant (LOP3+SHF+HADD2 = 2,007 instructions, 56 %) is irreducible, so this round (a) breaks its burstiness and (b) removes the overhead.

## 1. Dequant one sub-batch ahead, interleaved with the mma

Round 15's macro does, per sub-batch s: LDS.128 of s+1, then all 8 `deq_pair` of s, then 4 mma. All 20 warps therefore hit the ALU pipe in the same phase of every sub-batch (math_pipe_throttle 4.79). Move the dequant of sub-batch s+1 into the mma phase of sub-batch s:

```
// before the sub-batch loop: LDS.128 of sub-batch 0 + its 8 deq_pair -> B0[2][2] (named scalars)
for each sub-batch s:
    LDS.128 of sub-batch s+1 into the free uint4 pair      (1st)
    issue the 8 deq_pair of s+1 into B1                     (2nd - ALU work, in flight)
    ldm_x4 A0 (step 2s); 4 mma with B0                      (3rd - tensor work overlaps the ALU)
    ldm_x4 A1 (step 2s+1); 4 mma with B0's second half       (4th)
    swap B0/B1
```
So each sub-batch's 8 `deq_pair` are issued *before* the 8 mma that will consume them one sub-batch later, i.e. the ALU and tensor pipes are fed in the same instruction window. Registers: one extra decoded set = 8 `unsigned int` (round 15 used 81, cap 102).

## 2. Delete the per-pair stage selects by unrolling the pair loop twice

`par ? wd0 : wd2`, `par ? wd1 : wd3`, `par ? wd2 : wd0`, `par ? 2*WSB : 0`, plus `xrd/xwr` wrap-arounds generate ULOP3/UISETP/UMOV/BRA and the 99 unlabelled instructions. Replace with **two explicit pair bodies** (pair 2t and pair 2t+1) inside `for (int t = 0; t < 8; ++t)`, in which every stage index is a literal:
- pair 2t: weight read stages 0 and 1, prefetch to stages 2 and 3, x read offset `x0`, x write offset `x1`;
- pair 2t+1: weight read stages 2 and 3, prefetch to stages 0 and 1, x read offset `x1`, x write offset `x2`;
- then the three x offsets rotate by name: `x0 = x1; x1 = x2; x2 = old x0;` (register moves, no modulo).
This is a pure indexing change: the same chunks, the same stages, the same copies. Round 12 lost a submission on exactly this kind of edit, so: keep the *original* per-pair expressions in a comment next to each literal, and hand-trace t = 0 (chunks 0..3) and t = 7 (chunks 28..31) before submitting.

## 3. Trim the copy-path arithmetic
- Compute the two weight source pointers of the next pair *before* the pair body (`wsrcA`, `wsrcB`) instead of inside a lambda with a select.
- Replace the `issue_x` lambda's `src + k16r` with a second precomputed pointer that advances by `KBUF` per pair (no per-call 64-bit multiply).
- Hoist `4*mi` (the dequant shift) and the two `TB` offsets into consts computed once (they already are, keep them).

## MUST STAY BIT-IDENTICAL
Same k order and mma operands, same `deq_pair`, same `fmaf(sx, ga+gb, acc)` folds at the same positions (after sub-batch 3 into ga, after sub-batch 7 into gb), same `packed_w`/`packed_s` layouts, same tiling (32 rows x 160 cols, 640 threads, 20 warps = 2 row groups x 10 column groups, grid(ceil(n/160), 2) = 138 blocks), `xs[3][32][264]`, 4 x 10,240 B block-shared weight stages (91,648 B dynamic, `cudaFuncSetAttribute` kept), `cp_wait<0>`, one `cp_commit` per pair, one `__syncthreads()` per pair, `okW = (colBase + 16 <= n)` with the safe-column redirect, every warp executing every `cp.async`/`cp_commit`/`cp_wait`/`__syncthreads()`, no early return, the literal kernel name `w4a16_gemm_kernel`, both interface signatures, `m` unused. Do not change any addition, multiplication or rounding.

## Verify (report these numbers in your summary)
Instructions per SM-chunk <= 3,300 (from 3,554); math_pipe_throttle <= 3.5; `registers_per_thread` <= 102 with zero local-memory spills; `Elapsed Cycles` <= 73,000 (from 78,337); DRAM throughput >= 82 %; `dram__bytes_read.sum` unchanged ~23.8 MB; `LDSM.16.M88.4` still 160/SM-chunk. Target 30-31 us in the profile.

## PITFALLS
- Two of the last five rounds lost submissions to stage-rotation slips while restructuring this loop. Only loads, names and index expressions may change; if an edit would move a single addition, skip it.
- Do not unroll beyond 2 pair bodies (I-cache) and do not let ptxas unroll the outer `t` loop (`#pragma unroll 1`).
- If the extra decoded set pushes registers over 102, drop the `ga`/`gb` split to a single `gacc` (fold becomes `fmaf(s, gacc, acc)`) before reducing the pipeline depth.
- If `LDSM` rises above 160/SM-chunk, an `ldm_x4` was duplicated by the reordering - fix that before reporting.
