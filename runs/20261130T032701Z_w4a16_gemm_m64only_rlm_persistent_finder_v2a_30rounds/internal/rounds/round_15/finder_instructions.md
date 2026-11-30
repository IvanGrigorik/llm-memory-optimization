
GOAL: stop the compiler from duplicating work in round 14's inner loop. Round 14 profiles at 31.78 us / 81.2k cycles with DRAM 82.2 % (22.68 MB read = the floor), ALU pipe 32 %, LSU 38 %, tensor 27 %, and per SM per 128-k chunk it issues **4,678 instructions** where the hand count says ~3,300 are needed:
- `LOP3.LUT` 1,348 vs 640 expected (one per weight word) - ~700 extra
- `LDSM.16.M88.4` 320 vs 160 expected (8 per warp-chunk x 20 warps) - exactly 2x
- `HMMA.16816.F32` 380 vs 320 expected - 60 extra
- plus 46 IMAD.WIDE, 46 IMAD, 45 IADD3, 40 UIADD3, 36 IMAD.SHL.U32, 58 `T`, 128 unlabelled.
The cause is in the sub-batch loop: `uint4 qb[2][2]`, `unsigned int b0[2][2], b1[2][2]`, `unsigned int afr[2][4]` are local arrays indexed by `sb & 1`, `(sb+1) & 1` and `cur ^ 1`, and the accumulator is a *reference* chosen at run time (`float (&G)[2][4] = (sb < 4) ? ga : gb;`). The compiler answers that with reloads and extra address LOP3s. math_pipe_throttle is the top stall (5.17 of 13.16 warp-cycles per issued instruction), so every removed instruction is time.

## The change: fully explicit register dataflow, no dynamic indexing

Rewrite the pair body as **two straight-line halves** (chunk A into `ga`, chunk B into `gb`), each a fully unrolled sequence of 4 sub-batches of 2 k16 steps, with every buffer a *named scalar variable* rather than an array element:

```
// chunk A (x half-offset 0, weight stage (2gp)&3), accumulates into ga[2][4]
uint4 q0 = LDS128(wsA + 0*128), q1 = LDS128(wsA + TB + 0*128);      // sub-batch 0 words
uint4 r0 = LDS128(wsA + 1*128), r1 = LDS128(wsA + TB + 1*128);      // sub-batch 1 (prefetched)
unsigned int A0[4]; ldm_x4(A0, aboA);                               // step 0 fragments
#define SUBBATCH(off, qa, qb, G, next)  ...                          // one macro, expanded 8 times
```
Concretely, for each sub-batch s = 0..7 emit, in this order:
1. `LDS.128` of sub-batch s+1 into the *other* named pair (`r0/r1` <-> `q0/q1`), issued before anything else in the sub-batch;
2. the 8 `deq_pair` calls on the current pair (`q0.x, q0.y, q1.x, q1.y` for step 2s; `q0.z, q0.w, q1.z, q1.w` for step 2s+1), each into its own named `unsigned int bXX` (8 scalars, not an array);
3. `ldm_x4` for step 2s+1 into a second named fragment set `A1[4]`;
4. the 4 mma of step 2s (`G[0][0]`, `G[0][1]`, `G[1][0]`, `G[1][1]` with `A0`);
5. `ldm_x4` for step 2s+2 into `A0[4]` (skip when s == 7);
6. the 4 mma of step 2s+1 with `A1`.
Expansion: sub-batches 0..3 use `ga`, sub-batches 4..7 use `gb` - write them as two separate 4-step blocks with `ga`/`gb` named literally, so no runtime reference or ternary exists. Keep `ga`/`gb` as two distinct local arrays indexed only by compile-time constants (that is fine) and keep the folds at exactly the same points (after sub-batch 3 for chunk A, after sub-batch 7 for chunk B).

## Verification targets (the point of the round)
After the change, the profile must show, per SM per 128-k chunk:
- `LDSM.16.M88.4` = 160 (not 320)
- `HMMA.16816.F32` = 320
- `LOP3.LUT` <= 700 (not 1348)
- total instructions <= 3,800 (from 4,678)
- `registers_per_thread` <= 102 with zero local-memory spills (round 14 used 81; the explicit scalars may add ~10, that is fine)
If the LDSM count stays at 320, the duplicate is elsewhere: check whether `ldm_x4` is being called twice per step (it must be exactly one call per k16 step per warp) and whether the macro expansion duplicated it.

## MUST STAY BIT-IDENTICAL
Same k order, same mma operands and (mt,nt) rotation, same `deq_pair`, same `fmaf(sx, ga+gb, acc)` fold and fold positions, same `packed_w`/`packed_s` layouts, same tiling (32 rows x 160 cols, 640 threads, 20 warps, 2 row groups x 10 column groups, grid(ceil(n/160), 2) = 138 blocks), `xs[3][32][264]`, 4 x 10,240 B weight stages (91,648 B dynamic, `cudaFuncSetAttribute` kept), `cp_wait<0>`, one `cp_commit` per pair, `__syncthreads()` once per pair, `okW = (colBase + 16 <= n)` with the safe-column redirect, every warp executing every `cp.async`/`cp_commit`/`cp_wait`/`__syncthreads()`, no early return, the literal kernel name `w4a16_gemm_kernel`, both interface signatures, `m` unused.

## PITFALLS
- Rounds 10 and 12 each lost a submission to an unintended numeric change while restructuring this loop. Only loads, names and loop structure may change; if an edit would move a single addition, skip it. Diff the mma/fold lines against round 14 before submitting.
- Do not use `#pragma unroll 1` on the pair loop, but do force the sub-batch expansion (`#pragma unroll` or a macro) - a partially unrolled loop is what produced the array indexing in the first place.
- Keep the `__syncwarp()`-free structure of round 14 (its weight prefetch for both chunks is issued at the top of the pair, before any read of those stages); do not reintroduce a mid-pair prefetch.
- If the explicit version spills (local-memory requests > 0), drop the `ga`/`gb` split (single `gacc`) rather than abandoning the de-duplication, and keep the fold expression consistent.
