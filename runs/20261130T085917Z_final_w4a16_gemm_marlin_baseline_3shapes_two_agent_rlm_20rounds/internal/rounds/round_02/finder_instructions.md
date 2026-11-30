Base: round 1. Only kernel.cuh changes. Scope: the m=64 timed shape, which is the only config that runs `CALL_IF(4, 16, 4, 8)` (thread_m=64, thread_n=256, thread_k=64, group_blocks=8). m=1 and m=16 (thread_k=128/thread_n=128, g = group_blocks/thread_k_blocks = 1) must stay bit-for-bit equivalent in behaviour. Do not touch prepare_w4a16_weights, the CALL_IF list, the grid sizing added in round 1, or the interfaces.

WHY (round-1 numbers): m1/m16 are done - 781.7 GB/s of a 910 GB/s ncu peak = 86% (98.8% of the 782 GB/s that any kernel reaches on this part) with 32 k-tiles per block and no cross-block reduction. m64 is the only case left: 0.0512 ms, DRAM floor 23.3 MB / 782 GB/s = 29.8 us and tensor floor 5.77 GFLOP / 182 TFLOP/s = 31.7 us, i.e. the two are within ~10% of each other, so every pipeline drain and every barrier shows up directly in the time. The m64 config executes TWO `__syncthreads()` per 64-wide k tile: one from `wait_for_stage`, one from the patch `if (group_blocks != -1 && group_blocks / thread_k_blocks > 1) __syncthreads();` (8/4 = 2 > 1, so it fires at k == b_sh_wr_iters-2, i.e. once per k tile). In the m1 profile barrier is already the top stall (9559 of 25800 warp samples, `smsp__average_warps_issue_stalled_barrier_per_issue_active` = 4.71), and each of those barriers also holds back the issue of the next cp.async group.

CHANGE 1 - per-stage scale ring, which removes the second barrier.
The scale tile must live in the same pipeline slot as the A/B tile it belongs to, so it inherits exactly the same pipeline protection (written `stages` pipes before it is read) and no extra `__syncthreads()` is needed.
- In `fetch_to_shared`, the first parameter is already the target stage (`sh_a_stage = sh_a + a_sh_stage * pipe`, `sh_b_stage = sh_b + b_sh_stage * pipe`), so the scale already goes to the right slot. Only the fetch *condition* and the read index are wrong today. Replace
      if (group_blocks != -1 && pipe % (group_blocks / thread_k_blocks) == 0) {
        int4* sh_s_stage = sh_s + s_sh_stage * pipe;
        if (s_sh_wr_pred) cp_async4_stream(&sh_s_stage[s_sh_wr], &s[s_gl_rd]);
        s_gl_rd += s_gl_rd_delta;
      }
  with: issue the copy for EVERY tile into slot `pipe` (same address as the group start), and advance `s_gl_rd` only when the tile starts a new group. Add a 4th parameter `bool new_group = true` and write
      if (group_blocks != -1) {
        int4* sh_s_stage = sh_s + s_sh_stage * pipe;
        if (s_sh_wr_pred) cp_async4_stream(&sh_s_stage[s_sh_wr], &s[s_gl_rd]);
        if (new_group) s_gl_rd += s_gl_rd_delta;
      }
  At the call sites the group test is a compile-time constant because both loops are `#pragma unroll`:
      start_pipes:      fetch_to_shared(i, i, i < slice_iters, (i % (group_blocks / thread_k_blocks)) == 0);
      main loop:        fetch_to_shared((pipe + stages - 1) % stages, pipe, slice_iters >= stages,
                                        ((stages - 1 + pipe) % (group_blocks / thread_k_blocks)) == 0);
  (tile written at loop pipe p is tile `stages-1+p` of the window, and slice_row is always a multiple of group_blocks/thread_k_blocks, so that test is exact.)
- In `fetch_to_registers`, read the slot of the stage being read instead of the group-start stage:
      int4* sh_s_stage = sh_s + s_sh_stage * pipe;      // was: s_sh_stage * ((g) * (pipe / (g)))
- Delete the patch `if (group_blocks != -1 && group_blocks / thread_k_blocks > 1) __syncthreads();` inside the main loop entirely (and its comment).
Cost: at m64 the scale bytes are now fetched once per k tile instead of once per group, +0.7 MB of the 23.3 MB (3%), and the m64 DRAM floor is 3 us below its tensor floor, so this cannot make m64 DRAM-bound. At m1/m16 (g = 1) the condition was already always true and the read index was already `pipe`, so behaviour is unchanged - verify that by reading the two expressions, not by adding a runtime branch.

CHANGE 2 - 5 stages for the m64 instantiation.
Give CALL_IF a stage-count argument as in round 1 and use 5 for `(4, 16, 4, 8)` (keep 4 for the others, keep 6 for `(1, 8, 8, *)`). Shared memory: (a_sh_stage 512 + b_sh_stage 512 + s_sh_stage 32) int4 * 16 B = 16896 B per stage, so 5 stages = 84480 B, plus 1024 B of driver shared memory, still one block per SM and still under the existing 96 KB `cudaFuncSetAttribute` value. This raises the outstanding cp.async groups from 2 to 3 while the per-k-tile DRAM time (~3.4 us per SM at 6.8 GB/s) and tensor time (~1.6 us) are this close.

KEEP UNCHANGED: the literal kernel name `w4a16_gemm_kernel`, both interfaces, the `group_blocks == -1` (per-column scale) code path (it must still compile), `thread_block_reduce` / `global_reduce` / `write_result`, the round-1 grid sizing, and everything about the m1/m16 instantiations.

PITFALLS
- The `#pragma unroll` structure must stay intact so all shared indices remain compile-time constants; do not replace the unrolled pipe loop with a runtime loop.
- `s_gl_rd` must be advanced exactly once per group, not once per tile, otherwise the scales are read from the wrong group (silent wrong results, not a crash). Re-derive the tile index as `stages-1+pipe` for the main loop and `i` for start_pipes.
- Do not add `__launch_bounds__`; 130 registers/thread already gives 1 block/SM and capping would spill.
- No `#pragma unroll` of the outer `while (slice_iters)` loop.
- Since you cannot compile or profile, keep the diff to these two changes and describe in your summary the exact new text of `fetch_to_shared`, both call sites and the `fetch_to_registers` scale line, so I can check them.