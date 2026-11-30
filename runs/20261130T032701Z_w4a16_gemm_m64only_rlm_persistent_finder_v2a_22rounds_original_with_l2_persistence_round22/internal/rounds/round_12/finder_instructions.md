
GOAL: delete the remaining duplicate and conditional instructions from round 11. Round 11 profiles at 33.44 us / 87.5k cycles (the fastest profile so far; the harness clock of 50.5 us is noise on a 3.0 GHz-class clock ratio). Per SM per 128-k chunk it still issues 3,018 instructions in ~2,700 cycles while DRAM is 78.1 % and no pipe is above 46 %. The SASS shows three specific wastes, all pure overhead - remove them and change nothing else.

## WASTE 1: the second m-tile's A fragments are loaded twice (80 wasted LDSM per SM-chunk)
Per-line SASS counts: `LDSM.16.M88.4` appears 160 times per SM-chunk at the mma line and another 80 at `ldm_x4(a[ks][1], addr + 16*XS*2)`. The theoretical count is 10 warps x 2 m-tiles x 8 k-steps = 160, so 8 of the 16 LDSMs per warp-chunk are issued twice - the pipeline re-issues the next batch's LDSMs at the batch boundary. Each `LDSM.x4` costs 4 shared wavefronts, so this is ~320 wasted LSU cycles per SM-chunk (11 % of the chunk).
Fix: double-buffer the A fragments instead of re-loading them. Keep `unsigned int aCur[4][2][4], aNxt[4][2][4]` (64 registers, round 11 used 81 so this lands near 145 - still under the 204 that `__launch_bounds__(320)` allows; verify no spills).
```
loadA(aNxt, batch 0 address);                  // before the loop, 8 LDSM
for (int i = 0; i < 4; ++i) {                  // A/0, A/1, B/0, B/1
    if (i + 1 < 4) { decode(i+1); loadA(aNxt, addr(i+1)); }   // each LDSM issued exactly once
    for (ks = 0; ks < 4; ++ks) 4 mma from aCur[ks][mt];       // (mt,nt) rotated as in round 11
    swap(aCur, aNxt);
    if (i == 1) fold(chunk A); if (i == 3) fold(chunk B);
}
```
Every (m-tile, k-step) must appear in exactly one `ldm_x4` per pair. Check the final profile: `LDSM.16.M88.4` per SM-chunk must be 160, not 240.

## WASTE 2: the in-loop copy predicates (76 `T` + ~90 unlabelled instructions per SM-chunk)
`if (gp + 1 < npair)` (x + weight copies) and `if (gp + 2 < npair)` (mid-pair weight copy) generate predicate setup and branchy code in every iteration. Peel them: run the main loop for `gp = 0 .. npair-3` with **unconditional** copies (both `issue_x`, both `issue_w`, both `cp_commit`s), then a 2-iteration epilogue with the two conditions. `npair` is 16 at run time (k/256), so the peeled tail is 2 of 16 iterations - cheap, and the hot loop becomes straight-line.
Also drop the ternary `par ? wd1 : wd3` and `par ? wd2 : wd0` selects by unrolling the main loop by 2 pairs (4 chunks) so the stage indices are compile-time constants: `for (gq = 0; gq < (npair-2)/2; ++gq)` with an inner pair loop of 2 and all stage offsets written as literals (`wd0 + 2*WSB`, `xrd0/xrd1/xrd2`, ...).

## WASTE 3: 64-bit address arithmetic in the copy path (~28 IADD3 + 23 IMAD.SHL + 195 unlabelled per SM-chunk)
Round 11 recomputes `xsrc + 8*k`, `+16*k`, `+24*k` and advances three pointers per pair. Replace with: one `const __half* xsrc` advanced once per pair by `+256` halves, and three precomputed constant offsets `off8 = 8*k`, `off16 = 16*k`, `off24 = 24*k` (computed once before the loop, `k` is 4096 so they are just constants at run time). Same for the shared destinations: precompute the three `unsigned int` bases `xdst0/1/2` once and index them by the compile-time stage, so the copy path becomes 4 `LDGSTS` with `[base + imm]` operands and no per-iteration integer math.

## MUST STAY BIT-IDENTICAL
The order of k, the `ga`/`gb` split, `fmaf(sx, ga+gb, acc)`, `deq_pair`, the fragment conventions, `packed_w`/`packed_s` layouts, the tiling (32 rows x 160 cols, 320 threads, 138 blocks, 2 m-tiles x 2 n-tiles per warp), `xs[3][32][264]`, 4 x 10,240 B warp-private weight stages (91,648 B dynamic, `cudaFuncSetAttribute` kept), `cp_wait<1>`, one `cp_commit` per chunk, the barrier only on even chunks, the `__syncwarp()` before the mid-pair weight-stage reuse, `okW = (colBase + 16 <= n)` with the safe-column redirect, every warp executing every `cp.async`/`cp_commit`/`cp_wait`/`__syncthreads()`, no early return, the literal kernel name `w4a16_gemm_kernel`, both interface signatures, `m` unused.

## Expected
3,018 -> ~2,500 instructions per SM-chunk, ~320 fewer shared wavefronts, and the peeled loop removes the predicate/branch overhead: 33.4 -> 29-31 us. Verify in the profile: LDSM = 160 per SM-chunk, `registers_per_thread` <= 160 with zero spills, DRAM throughput >= 78 %, `dram__bytes_read.sum` unchanged at ~23.8 MB.

## PITFALLS
- Round 10 lost two submissions to arithmetic-level changes (1-ulp). This round must not alter any add/multiply, only loads and loop structure. If a change would move a single addition, skip it.
- Keep the stage bookkeeping explicit (`% 3` for x, `& 3` for weights) and hand-trace gq = 0, 1 and the last two peeled pairs before submitting.
- Do not let the compiler unroll the main loop beyond the 2-pair unroll (`#pragma unroll 1` on the outer loop); the body is already large and a spill would cost more than the instructions saved.
- If registers exceed 160 and a spill appears, drop the A double-buffer to 2 k-steps (32 registers) rather than abandoning the dedup.
