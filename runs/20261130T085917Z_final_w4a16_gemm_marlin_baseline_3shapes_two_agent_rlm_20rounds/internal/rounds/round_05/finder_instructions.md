Base: round 1 (fastest correct round). Only kernel.cuh changes. Scope: the prob_m > 16 path (the m=64 timed shape, config (4,16,4,8)). Leave the prob_m <= 16 path - CALL_IF(1,8,8,*) with 6 stages, its grid sizing and its scale code - exactly as in round 1; m1/m16 are at 86% of DRAM peak and must not move. Do not touch prepare_w4a16_weights' packing, the interfaces, thread_block_reduce / global_reduce / write_result, or the scale fetching (rounds 2 and 3 changed those and lost).

DIAGNOSIS
Harness times: m1 0.04294, m16 0.04301, m64 0.0512 ms. The ncu profile of the same kernel at m1 shows a 29.79 us kernel at 781.7 GB/s (23.29 MB read) = 86% of the 910 GB/s peak. All three shapes read the same ~23.3 MB of packed weights, so m1/m16 are at the DRAM ceiling, while m64 is ~8 us above them. m64 needs only 5.77 GFLOP, i.e. ~16 us of tensor time at this GPU's 364 TFLOP/s dense FP16, so it is DRAM-bound too (floor ~30 us) and the extra 8 us is stall: with (4,16,4) the template gives thread_k_blocks=4 and g = group_blocks/thread_k_blocks = 2, so the round-0 patch fires and the block executes TWO `__syncthreads()` per 64-wide k tile (40 per block over 20 tiles), and `iters=20 < k_tiles=64` makes `slice_count = 4`, so every block also runs a serialized 4-deep `barrier_acquire` / `global_reduce` / `barrier_release` chain per column slice. Barrier is already the top warp stall at m1 (9559 of 25800 samples). Round 3 removed the double barrier but had to drop to 3 stages (84.5 KB of the 101 KB budget) and lost 2%, so stage depth must be preserved.

CHANGE - for prob_m > 16 use thread_n = 128 (thread_n_blocks = 8) and thread_k = 128 (thread_k_blocks = 8).
In `marlin_cuda`'s config selection, the else branch becomes `thread_k = 128; thread_n = 128;` (it is currently 64 / 256). Keep thread_n = 128 for the prob_m <= 16 branch as it already is. Then:
- g = group_blocks/thread_k_blocks = 8/8 = 1, so the patch `if (group_blocks != -1 && group_blocks / thread_k_blocks > 1) __syncthreads();` compiles out: ONE barrier per 128-wide k tile instead of two per 64-wide tile.
- n_tiles = prob_n/16/8 = 86, k_tiles = prob_k/16/8 = 32, iters = ceildiv(32*86, 142) = 20, slice_count drops from 4 to 2-3 (I simulated the stripe math: 137 blocks do 20 tiles, slice_count values are 2 and 3 instead of a uniform 4).
- Per-stage shared memory becomes (a_sh_stage 1024 + b_sh_stage 512 + s_sh_stage 16) int4 = 24,832 B, so FOUR stages fit in 99,328 B (<= 101,376 opt-in, and 99,328 + 1,024 driver <= 102,400 per SM) - the 4-stage depth that round 3 had to give up is kept, and in-flight bytes rise from 3x16.9 KB to 3x24.8 KB per block.

CALL_IF / stage-count / smem plumbing (round 1 already has a stage parameter and a smem_bytes<TM,TN,TK,ST> helper - reuse them):
    CALL_IF(2, 8, 8, 8)   // 17 <= m <= 32, not timed but keep it so the list is complete
    CALL_IF(3, 8, 8, 8)   // m=33 correctness shape
    CALL_IF(4, 8, 8, 8)   // m=64 timed shape
with STAGES = 4 for these (SMEM = 4*1552*16 = 99,328 B for (4,8,8), 82,944 B for (3,8,8), 66,560 B for (2,8,8)). Keep the existing (1,8,8,-1) / (1,8,8,8) entries at 6 stages and keep the old (m,16,4,*) entries in the list - they simply become unreachable. Set the MaxDynamicSharedMemorySize attribute for the new instantiations in prepare_w4a16_weights alongside the existing ones.

WHY THE CONSTEXPRS WORK (check these against the generic code before compiling; they all follow from the kernel's own formulas)
- a_sh_stride = 16*8/8 = 16 int4 per row (128 k), a_sh_stage = 16*64 = 1024 int4, a_sh_wr_iters = 1024/(16*(256/16)) = 4, a_sh_rd_delta_o = 2*((256/32)/(8/4)) = 8, a_sh_rd_delta_i = 256. Warp base offsets 2*(warp/2) = 0,0,2,2,4,4,6,6 plus delta_o 8 cover the 16 int4 of a row exactly once for b_sh_wr_iters = 2 steps: 4 k-groups x 32 k = 128 k. No overlap, no gap.
- b_sh_stride = 32*8/4 = 64 int4, b_sh_stage = 64*8 = 512 int4, b_sh_wr_iters = 512/256 = 2 = thread_k_blocks/k_groups = 8/4. b_sh_wr_iters must be >= 2 or the main loop's `if (k == b_sh_wr_iters - 2)` fetch never fires and the kernel hangs - do NOT use thread_n = 64 (that would give b_sh_wr_iters = 1).
- thread_block_reduce: red_off = threads/b_sh_stride/2 = 256/64/2 = 2, red_idx = threadIdx.x/64 in 0..3, i = 2 then 1 -> a correct 4-way tree over the 4 k-groups.
- thread_k must divide group_blocks (=8): 128 is the largest valid value. Do not use 256.

KEEP UNCHANGED: the literal kernel name `w4a16_gemm_kernel`, both interfaces, the `group_blocks == -1` path (must still compile), the round-1 grid sizing `blocks = min(prob_n/thread_n, sms)` for prob_m <= 16, `blocks = sms` otherwise, the `parallel` / thread_m_blocks loop, and the scale fetch and patch-barrier source lines (they must stay literally as in round 1; the patch simply becomes dead code at g = 1).

PITFALLS
- Do not add __launch_bounds__; the (4,8,8) instantiation needs ~130-200 registers and 1 block/SM, and capping would spill. No spills are acceptable.
- Do not change the stage count of the m1/m16 instantiation, and do not change thread_n for prob_m <= 16.
- prob_n must be divisible by thread_n=128: 11008, 2048 and 1024 all are. The `prob_n % thread_n` guard already covers this.
- You cannot compile or profile. In your summary, list for (4,8,8,8): a_sh_stage, b_sh_stage, s_sh_stage, a_sh_wr_iters, b_sh_wr_iters, a_sh_rd_delta_o, a_sh_rd_delta_i, red_off, SMEM, stages; confirm b_sh_wr_iters >= 2 and that the m1/m16 instantiations are unchanged.