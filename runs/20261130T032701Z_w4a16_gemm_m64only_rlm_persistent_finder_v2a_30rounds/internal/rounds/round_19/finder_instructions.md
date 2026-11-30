
GOAL: keep DRAM continuously busy by de-synchronizing the copy issue across the block's 20 warps. Round 16/18 measure 31.2-33.6 us in the profile at 78,088 elapsed cycles, DRAM 78-84 % (22.68 MB read, floor 24.9 us at ~910 GB/s), ALU 32 %, LSU 38 %, tensor 27 %, IPC 1.51, 20.7 warps. The pair period is 4,880 cycles but the DRAM only needs ~3,700 to deliver that pair's 1.42 MB, i.e. the memory is idle ~20 % of the time. Cause: all 20 warps of a block issue their copies (2 x `cp.async` + 1 weight `cp.async` per thread) in the same ~3-instruction burst at the top of the pair, so every SM's request stream is a burst followed by a long compute phase. Round 18's ALU/mma reorder changed nothing (identical instruction count), so this is the remaining structural lever: spread the same copies over the pair, one issue point per warp.

## The change: per-warp copy issue point inside the pair body

The copies for pair p+1 (x tile into x stage `(p+1)%2`, weight chunks 2p+2 and 2p+3 into stages `(2p+2)&3` and `(2p+3)&3`) are moved out of the pair prologue and issued at a sub-batch boundary that depends on the warp:

```
const int slot = threadIdx.x >> 5;          // 0..19
const int iss  = slot & 3;                  // 0..3 -> issue after sub-batch 0,1,2,3 of chunk A
...
// inside the pair body, at the END of sub-batch `sb` (sb = 0..7, compile-time constant per macro):
if (sbIdx == iss) {                        // warp-uniform predicate, evaluated once per pair
    issue_x(next_x_src, next_x_dst);        // 2 cp.async (only threads < 512 copy)
    issue_w(next_w0_src, next_w0_dst);      // 1 cp.async
    issue_w(next_w1_src, next_w1_dst);
    cp_commit();                            // exactly one commit per thread per pair, as now
}
```
Details:
- `sbIdx == iss` only for sb = 0..3, so every thread issues and commits inside the first half of the pair, leaving >= half a pair (~2,400 cycles) of slack before `cp_wait<0>()` at the top of pair p+1 - more than the current burst has.
- Implement it as a warp-uniform branch (`if (iss == 0) {...} else if (iss == 1) {...}` placed at the four macro expansion points, or a `switch (iss)` with the four cases), so no divergence and no per-thread recomputation.
- Threads 512..639 (warps 16..19) do not copy x but must still commit at their own issue point (one commit per thread per pair, exactly as now).
- The `gp + 1 < npair` guard moves with the copies (predicate the copies at the last pair; keep the commit unconditional so the pending-group count stays uniform).
- Keep `cp_wait<0>()` + `__syncthreads()` at the top of every pair, exactly as in round 16. Nothing else about the pipeline changes: 4 weight stages, 3 x stages of 256 k, one commit group per pair per thread.

Why this is safe: the stages written are the ones not read during pair p (weight stages `(2p+2)&3`, `(2p+3)&3`; x stage `(p+1)%2`), the previous readers of those stages finished pair p-1 before the barrier at the top of pair p, and each thread commits once per pair before the next `cp_wait<0>`. Only the *time* at which the copies are issued changes.

## MUST STAY BIT-IDENTICAL
Same k order, same mma operands and order, same `deq_pair`, same `fmaf(sx, ga+gb, acc)` folds at the same positions, same sub-batch macros and register dataflow (including round 18's ordering - do not revert it), same `packed_w`/`packed_s` layouts, same tiling (32 rows x 160 cols, 640 threads, 20 warps = 2 row groups x 10 column groups, `grid(ceil(n/160), 2)` = 138 blocks), `xs[3][32][264]`, 4 x 10,240 B block-shared weight stages (91,648 B dynamic, `cudaFuncSetAttribute` kept), `okW = (colBase + 16 <= n)` with the safe-column redirect, every warp executing every `cp_commit`/`cp_wait`/`__syncthreads()`, no early return, the literal kernel name `w4a16_gemm_kernel`, both interface signatures, `m` unused. Do not change any addition, multiplication or rounding, and do not change the pipeline depth, the number of commit groups or the stage counts (round 17 tried that and lost 4.5 us).

## Verify and report
`dram__bytes_read.sum` unchanged ~22.7 MB; DRAM throughput >= 88 %; `Elapsed Cycles` <= 73,000 (from 78,088); instructions per SM-chunk unchanged at ~3,554; `wait` stall <= 0.8; `registers_per_thread` <= 102, zero spills; `LDSM` still 160 and `HMMA` still 320 per SM-chunk. Target 29-30 us.

## PITFALLS
- Five of the last nine rounds lost a submission to a stage-rotation or arithmetic slip. This round changes only *where* the copy statements sit: diff against round 18 and confirm the only differences are the moved copy block, the per-warp predicate and the commit placement.
- Each thread must commit exactly once per pair, in every pair, including the last one; a missing commit makes `cp_wait<0>` hang or release the wrong group.
- Do not spread the copies beyond sub-batch 3: a copy issued at the end of the pair has no slack before the wait and would stall it.
- If DRAM throughput does not improve, report the numbers in your summary rather than adding a deeper pipeline.
