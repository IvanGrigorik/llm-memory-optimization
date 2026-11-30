Base: round 1 (the fastest correct round; do NOT build on round 2). Only kernel.cuh changes. Scope: the m=64 timed shape and the two correctness shapes with prob_m > 16. Leave the prob_m <= 16 path (m=1, m=16, CALL_IF(1,8,8,*) with 6 stages) exactly as in round 1 - it is at 86% of DRAM peak and must not be touched.

DIAGNOSIS (round-1 numbers, m64 = 0.0512 ms vs m1/m16 = 0.0430)
m64 uses thread_m=64 / thread_n=256 / thread_k=64, i.e. template args (thread_m_blocks=4, thread_n_blocks=16, thread_k_blocks=4, group_blocks=8). With thread_k_blocks=4 the k-groups per tile are (threads/32)/(thread_n_blocks/4) = 2, so `group_blocks/thread_k_blocks = 2 > 1` and the round-0 patch `if (group_blocks != -1 && group_blocks / thread_k_blocks > 1) __syncthreads();` fires once per k-tile. Together with the `wait_for_stage` barrier that is TWO block-wide __syncthreads per 64-wide k tile, and 20 tiles per block. Barrier is already the top warp stall in the m1 profile (9559 of 25800 samples), m64 has 4x more barriers per unit of work than m1 (which uses thread_k_blocks=8), and only `stages-2 = 2` cp.async groups (34 KB) are in flight. m64 is at ~57% of DRAM peak and ~30% of tensor peak, so it is stall-bound, not bandwidth-bound.

CHANGE 1 - use thread_k = 128 for prob_m > 16 (new instantiation (4,16,8) and (3,16,8)).
In `marlin_cuda`, the else branch `thread_k = 64; thread_n = 256;` becomes `thread_k = 128; thread_n = 256;`. Then thread_k_blocks = 8, so `group_blocks/thread_k_blocks = 1`, the patch __syncthreads() is compiled out, and there is exactly ONE __syncthreads per 128-wide k tile (10 tiles per block instead of 20, and 1 barrier each instead of 2). Do not edit the patch line itself; it disappears by itself at g == 1.
Add the two CALL_IF entries with the new stage count (see CHANGE 2):
    CALL_IF(3, 16, 8, 8)   // m=33 shape
    CALL_IF(4, 16, 8, 8)   // m=64 timed shape
and keep the existing (1,8,8,-1) / (1,8,8,8) entries. Keep the (3,16,4,*) / (4,16,4,*) entries as they are (they simply become unreachable) - do not delete anything else from the list, and keep the thread_m_blocks/par loop in marlin_cuda untouched.

CHANGE 2 - per-instantiation stage count and exact shared-memory size.
Round 1 added a stage parameter to CALL_IF; extend it so each instantiation also sets its own shared-memory size, computed from the kernel's own constexprs:
    constexpr int A_SH = 16 * THREAD_K_BLOCKS / 8 * 16 * THREAD_M_BLOCKS;   // int4 per stage
    constexpr int B_SH = (32 * THREAD_N_BLOCKS / 4) * THREAD_K_BLOCKS;
    constexpr int S_SH = 16 * THREAD_N_BLOCKS / 8;
    constexpr int SMEM = STAGES * (A_SH + B_SH + S_SH) * 16;
and use that SMEM in both cudaFuncSetAttribute(MaxDynamicSharedMemorySize) and the <<<blocks, THREADS, SMEM, stream>>> launch argument. Use 3 stages for the (3,16,8,8) and (4,16,8,8) instantiations. For those: A_SH = 1024, B_SH = 1024, S_SH = 32 int4, so SMEM = 3 * 2080 * 16 = 99,840 B (under the 101,376 B per-block opt-in limit, and 99,840 + 1,024 driver bytes = 100,864 B under the 102,400 B per-SM limit, so still 1 block/SM). Keep 6 stages for (1,8,8,*) (SMEM = 75,264 B). Do not raise shared memory for the m1/m16 path and do not add __launch_bounds__ (the m64 instantiation needs ~180-200 registers for its 128 accumulators; it must stay 1 block/SM and must not spill).

WHY THIS IS SAFE (verify these constexpr values in your head before compiling, they all follow from the generic code):
- a_sh_stride = 16*8/8 = 16 int4 per A row, a_sh_stage = 16*64 = 1024 int4 (16 KB), a_sh_wr_iters = 1024/(16*(256/16)) = 4, a_gl_rd_delta_o = 16 int4 = 128 k, a_sh_rd_delta_o = 2*((256/32)/(16/4)) = 4 int4, a_sh_rd_delta_i = 16*16 = 256 int4, so the warp-group k interleave (group0 at int4 offsets 0,4,8,12; group1 at 2,6,10,14 of a 16-int4 row) exactly covers the 128 k of the tile.
- b_sh_stride = 32*16/4 = 128 int4, b_sh_stage = 128*8 = 1024 int4 (16 KB), b_sh_wr_iters = 1024/256 = 4 = number of k sub-blocks per warp group (thread_k_blocks/k_groups = 8/2) - so the k loop `for (k = 0; k < b_sh_wr_iters; k++)` runs 4 times and `frag_b_quant[k % 2]` double-buffering still works.
- thread_block_reduce: red_off = threads/b_sh_stride/2 = 256/128/2 = 1, unchanged from (4,16,4), so the 2 k-groups reduce exactly as before.
- Scale path with g = 1: `pipe % (group_blocks/thread_k_blocks) == 0` is true for every pipe, and the read index `s_sh_stage * (g * (pipe/g))` = pipe. Nothing to change, and do not change the scale code.

KEEP UNCHANGED: the literal kernel name `w4a16_gemm_kernel`, both interfaces, prepare_w4a16_weights and the packed layouts, the round-1 grid sizing `blocks = min(prob_n/thread_n, sms)` for prob_m <= 16, the group_blocks == -1 code path, thread_block_reduce / global_reduce / write_result, and the (1,8,8,*) instantiations.

PITFALLS
- Round 2 lost 20% on m64 by combining a scale-layout change (per-stage scale ring, which also broke correctness on the first attempt by reading s_gl_rd before advancing) with stages=5. Do not touch the scale fetching or the patch barrier at all this round; the barrier disappears purely because g becomes 1.
- thread_k_blocks must divide group_blocks (8): valid thread_k are 16,32,64,128 only. 128 is the maximum; do not try 256 (8/16 = 0 would divide by zero in `pipe % (group_blocks/thread_k_blocks)`).
- prob_n must be a multiple of thread_n=256 for every prob_m>16 case: 11008, 2048 and 1024 all are. Do not change thread_n.
- Keep the `#pragma unroll` structure so every shared index stays a compile-time constant.
- You cannot compile or profile: in your summary, list the final constexpr values you expect for (4,16,8) (a_sh_stage, b_sh_stage, s_sh_stage, a_sh_wr_iters, b_sh_wr_iters, a_sh_rd_delta_o, red_off, SMEM, stages) and the register/occupancy expectation, so I can check them against my derivation.