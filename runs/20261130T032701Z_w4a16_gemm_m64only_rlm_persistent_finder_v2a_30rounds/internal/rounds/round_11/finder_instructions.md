
GOAL: hide the shared-memory latency inside each warp; change NOTHING about the arithmetic. Round 10's kernel is byte-identical to round 9's (verified: zero diff) and measures 35.5 us / 93.0k cycles. The profile says the kernel is latency-bound, not pipe-bound: `Issued Warp Per Scheduler` 0.23, 2.48 active warps per scheduler, `Warp Cycles Per Issued Instruction` 10.62, DRAM 73.7 %, L1 33 %, tensor ~25 %, ALU 18 %. Per SM per 128-k chunk it issues 3,235 instructions in 2,900 cycles, i.e. ~0.56 instructions per warp per cycle - the warps are mostly waiting. The stalls are math_pipe_throttle 3.18, **long_scoreboard 2.06**, barrier 1.35, wait 1.27. long_scoreboard is the `LDS`/`LDSM` -> consumer distance: round 9's `batch()` issues 2 `ldm_x4` and immediately 4 mma on them, and the weight `LDS.128` is used by `deq_pair` one instruction later, so each k-step exposes a full shared-memory latency that only 2.5 warps per scheduler can cover. Fix: a 1-batch-deep software pipeline inside the pair.

## HARD CONSTRAINT: the arithmetic must be bit-identical to round 9/10
Round 10 lost two submissions: the split-k atomic combine (double FP16 rounding) and a geometry change that moved two outputs by 1 ulp. Do NOT change: the order of k, the `ga`/`gb` split, the `fmaf(sx, ga+gb, acc)` fold, `deq_pair`, `ldm_x4`, `mma16816`, the layouts (`packed_w`, `packed_s`), the tiling, or the epilogue. This round only reorders *independent* instructions.

## 1. Flatten the four batches of a pair into one pipelined sequence

A pair = chunk A (k-steps 0..7, x half-offset 0, weight stage `(2gp)&3`) and chunk B (k-steps 0..7, x half-offset 256 bytes, weight stage `(2gp+1)&3`). Keep that structure and the two folds, but reorganise the compute as 4 batches of 4 k-steps (A/0, A/1, B/0, B/1) driven by a 2-stage pipeline:

```
// decode batch 0 (LDS.128 x4 + 16 deq_pair) into bCur before the loop
for (int i = 0; i < 4; ++i) {
    if (i + 1 < 4) decode(batch i+1) into bNxt;    // issue LDS + deq_pair of the NEXT batch first
    issue all 8 ldm_x4 for batch i (2 m-tiles x 4 k-steps) into aA[4][4];
    issue the 16 mma of batch i;
    swap(bCur, bNxt);
    if (i == 1) fold(chunk A scales);
    if (i == 3) fold(chunk B scales);
}
```
Two things must be true in the emitted code:
- the `LDS.128` of batch i+1 is issued before the mma of batch i (so its latency is covered by 16 mma), and
- the 8 `ldm_x4` of batch i are issued before the first mma of batch i (so k-step 0's LDSM is covered by 7 other LDSMs).
Registers this needs: A fragments 4 k-steps x 2 m-tiles x 4 = 32, two decoded b sets 2 x 16 = 32, accumulators `acc`/`ga`/`gb` 48, pointers ~20 -> ~132. That is fine: `__launch_bounds__(320)` with no min-blocks gives 204 registers/thread, and round 9 used only 108. Verify `registers_per_thread` <= 180 with **zero** local-memory spills (a spill would be much worse than the stall it removes).

## 2. Give the mma chains more slack without touching the sum order
Within a batch, order the 16 mma so consecutive instructions target different accumulators: for k-step ks emit (mt,nt) = (0,0),(0,1),(1,0),(1,1) and let ks advance - never two consecutive mma on the same accumulator register set. The `ga`/`gb` split already gives 8 chains of depth 4 per chunk; keep it.

## 3. Keep everything else byte-identical
`xs[3][32][264]`, 4 x 10,240 B warp-private weight stages (91,648 B dynamic, `cudaFuncSetAttribute` kept), `cp_wait<1>`, one `cp_commit` per chunk, barrier only on even chunks, the `__syncwarp()` before the mid-pair weight-stage reuse (round 9's racecheck fix), the static 4-step x copy schedule, hoisted/incrementing pointers, `okW = (colBase + 16 <= n)` with the safe-column redirect, every warp executing every `cp.async`/`cp_commit`/`cp_wait`/`__syncthreads()`, no early return, the literal kernel name `w4a16_gemm_kernel`, both interface signatures, `m` unused.

## 4. Second, independent latency lever (only if registers permit)
After the pipeline above compiles cleanly, if `registers_per_thread` <= 150 and there are no spills, also hoist the *scale* `__ldg` of the next pair (`sp + n` / `sp + 2n`) to the start of the current pair so the two `LDG.E.CONSTANT` per chunk are never on the critical path. Do not restructure anything else for this.

## How to check
Profile after the change: `long_scoreboard` should drop from 2.06 toward ~1.0, `Issued Warp Per Scheduler` should rise from 0.23 to 0.3+, `Elapsed Cycles` per chunk from 2,900 to <= 2,400, DRAM throughput above 77 %, `dram__bytes_read.sum` unchanged at ~23.8 MB, and `smsp__inst_executed.sum` no higher than round 9's 10.9M (the reorder must not add instructions). Target 27-30 us.

## PITFALLS
- Any change in the order of additions, the fold expression, or a layout breaks correctness at the 1-ulp level - round 10 is the evidence. Reordering *independent* loads/mma is the only permitted change.
- Keep the stage bookkeeping exactly as round 9/10: chunk gg reads x stage `(gg>>1)%3` at half-offset `128*(gg&1)`; the mid-pair weight prefetch (chunk 2gp+4 -> stage `(2gp)&3`) must stay after the `__syncwarp()` that closes chunk A's reads. If you move the dequant of chunk B's batches earlier, that prefetch must stay after *all* reads of stage `(2gp)&3` - hand-trace it.
- Do not let the compiler unroll the pair loop (`#pragma unroll 1` on it); the body is already large.
- If a spill appears, reduce the A-fragment prefetch to 2 k-steps (16 registers) before giving up on the pipeline.
