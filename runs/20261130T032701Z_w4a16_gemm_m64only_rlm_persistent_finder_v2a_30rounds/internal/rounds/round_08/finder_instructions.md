
GOAL: cut round 5's stall time, which is where its headroom is. Round 5 (36.3 us, 88.9k cycles) has the lowest per-SM pipe cost of all designs - ALU 15.7 %, FMA-fp16 10.6 %, LSU 27 %, L1 34.5 %, tensor 24.6 %, DRAM 72 % - because with 2 m-tiles x 2 n-tiles per warp the weights are dequantised once per SM and A fragments are reused over 2 n-tiles. It is purely latency-bound: 10 warps, `Warp Cycles Per Issued Instruction` 11.47, stalls math_pipe_throttle 4.04 (35 %), barrier 2.11 + wait 1.48 (31 %), long_scoreboard 1.02, mio_throttle 1.0. Round 7 (20 warps) is instead shared-pipe bound (mio_throttle 6.5, 1360 wavefronts/SM-chunk for A fragments) and no faster. Stay on round 5's tile and attack its two stalls: (1) 4x fewer block barriers by staging x in 256-k units, (2) more instruction-level parallelism in the dequant chain so the SHF->LOP3->HADD2 latency is covered inside a warp instead of needing more warps.

## 1. prepare_w4a16_weights: UNCHANGED
Keep round 5's layout bit-for-bit: `((gg*ntiles + ti)*512) + t2*128 + gr*16`, nibble-pair interleave, `packed_s[gg*n + c]`, same repack kernels.

## 2. Main kernel: round 5 geometry, new staging

Launch: `grid(ceil(n/160), 2)` = 138 blocks, **320 threads (10 warps)**, `__launch_bounds__(320)`. Block = 32 rows x 160 columns, warp `w = threadIdx.x>>5` covers rows 0..31 (2 m-tiles) x columns `blockIdx.x*160 + 16*w` (2 n-tiles). Keep `acc[2][2][4]`, `gacc[2][2][4]`, `deq_pair`, the mma/fragment conventions, the fp32 per-128-k scale fold, the epilogue, `okW` and the clamped tile index.

### x staged in 256-k units (the barrier change)
`__shared__ __half xs[3][32][264];`   // 3 stages x 256 k, 50,688 B. 264 halves = 528 B per row (528 % 128 = 16, so 8 rows hit banks 0,4,...,28: ldmatrix conflict-free; 528 = 33*16, so cp.async destinations stay 16-B aligned).
Chunk gg reads stage `(gg>>1)%3` at half-offset `128*(gg&1)`; ldmatrix address = `smem_u32(&xs[(gg>>1)%3][lrow][128*(gg&1) + lcol])` with the same `lrow/lcol` mapping as round 5, and the second m-tile 16 rows further on.
**`__syncthreads()` only when `(gg & 1) == 0`** (16 barriers instead of 32), immediately after `cp_wait<2>()`, before touching the new x stage.

### x copies: one block ahead (2 chunks), 3 buffers
At every even iteration gg (including gg = 0 in the prologue): all 320 threads copy 32 rows x 256 halves = 16 KB into stage `((gg>>1)+1)%3`, i.e. chunks gg+2 and gg+3, with `for (i = tid; i < 1024; i += 320) { r = i>>5; j = (i&31)*8; cp_async16(dst(r, j, stage), x + (row0+r)*k + (gg+2)*128 + j); }` (1024 = 32 rows x 32 chunks of 8 halves).
Safety check you must preserve: stage `((gg>>1)+1)%3` is not the stage being read at gg (which is `(gg>>1)%3`) nor the one read at gg+1, and the block that used it (chunks gg-4, gg-3) finished before the barrier at gg. Issue at gg -> guaranteed complete by `cp_wait<2>` at gg+3, needed at gg+2: safe.

### weights: warp-private, 4 stages, no barrier
Dynamic shared `extern __shared__ __align__(16) unsigned char wsm[];` with 4 stages x 10,240 B = 40,960 B (total 50,688 + 40,960 = 91,648 B, keep the `cudaFuncSetAttribute(..., MaxDynamicSharedMemorySize, 40960)` opt-in).
Warp w owns tiles `blockIdx.x*20 + 2*w` and `+2*w+1` (its own 16 columns) and stages both: `ti = blockIdx.x*20 + 2*w + (lane>>4)`, source `packed_w + ((size_t)(gg+3)*ntiles + min(ti, ntiles-1))*512 + (lane&15)*16`, dest `wsm + ((gg+3)&3)*10240 + (2*w + (lane>>4))*512 + (lane&15)*16`. That is 2 x 16 B per lane, one per n-tile; no other warp touches those bytes, so **no barrier is required for weights** - only `cp_wait<2>()`, which is per-thread.
One `cp_commit()` per iteration by every thread (even when the copy is predicated off) so all threads have identical group counts. Prologue: iterations -2, -1 and 0 prime weight chunks 0..2 (3 groups) and x stages 0 and 1; then in iteration gg issue weight chunk gg+3 and (even gg) the x copies for stage (gg>>1)+1, one commit.

### dequant ILP (the math_pipe_throttle change)
Round 5 issues 1 uint4 LDS + 2 deq_pair and immediately 4 mma, so the ALU chain's latency is exposed. Batch **4 k-steps** instead: load the two `uint4` per n-tile (k-steps 4t..4t+3), run all 8 `deq_pair` (4 per n-tile) into `uint b[2][4]` (2 n-tiles x 4 half2 pairs), and only then issue the 16 `mma.m16n8k16` (2 m-tiles x 2 n-tiles x 4 k-steps). Registers grow by ~8 (round 5 used 87); verify no spills and `registers_per_thread <= 128`.
Per 128-k chunk run 2 such groups: `uint4 q0 = *(const uint4*)(ws + (2*w+0)*512 + (2*t)*128 + gr*16);` (and q1 for the second n-tile), then 8 `deq_pair` into `b[2][4]`, then the 4 ldmatrix.x4 for k-steps 4t..4t+3 and 16 mma. Keep round 5's b-register meaning (`q.x/q.y` = the half2 pair of k-step 2t2, `q.z/q.w` = k-step 2t2+1).

## Keep unchanged
`deq_pair`, mma/fragment conventions, epilogue mapping, `packed_s`, the literal kernel name `w4a16_gemm_kernel`, both interface signatures, `m` unused, `okW = (colBase + 16 <= n)` with the safe-column redirect, and the rule that every warp executes every `cp.async`/`cp_commit`/`cp_wait`/`__syncthreads()` and never returns early.

Check in the profile: barrier stall should drop from 2.11 to ~1, math_pipe_throttle from 4.04 to ~3, DRAM throughput above 80 %, and `Block Limit Shared Mem` = 1 (91.6 KB, one block per SM is intended). Target 30-32 us.

## PITFALLS
- Round 6's lesson: do not split into more blocks per SM (it duplicated the x tile in L2 and lost 4.5 us).
- Round 5's lesson: 10 warps is enough only if the barrier and the dequant latency are covered - that is the entire point of this round; do not "fix" it by adding warps (that is round 7, 34.6 us, shared-pipe bound).
- The x-stage parity, the even-iteration barrier and the one-block-ahead copy must stay consistent: chunk gg reads stage (gg>>1)%3, the copy at gg writes stage ((gg>>1)+1)%3. Hand-trace gg = 0,1,2,3 and gg = 30,31 (last chunk pair) before submitting.
- `xs[3][32][264]` must not change shape; the ldmatrix row stride depends on 264.
- Do not multiply fp16 weights by the scale; keep `acc`/`gacc` zeroed before the k loop and `"+f"` on all four mma operands.
- Round 6 lost a submission to a stage-rotation bug: keep stage indices as explicit `% 3` / `& 3` expressions, never as an incrementing counter.
