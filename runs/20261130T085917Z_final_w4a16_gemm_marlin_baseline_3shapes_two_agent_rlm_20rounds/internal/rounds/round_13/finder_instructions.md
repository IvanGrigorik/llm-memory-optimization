Base: round 12 (0.04291 / 0.04301 / 0.04622). Start from round 12's kernel.cuh verbatim. Only kernel.cuh changes. This round is ONE controlled experiment on the m <= 16 instantiation, and it is the last structural idea I have for the two shapes that dominate the score.

THE HYPOTHESIS
Every timed call measures ~12.3 us MORE than the kernel itself: ncu reports 29.89 us for the m1 kernel (23.28 MB at 779 GB/s) while the harness reports 42.2-43.0 us, and the same +12 us appears at m16 and m64. The kernel is at 97% of its DRAM floor, so that fixed per-call cost is 29% of the measured time and it is the only large term left. One component we can control is the dynamic shared memory request: 100,352 B (round 12, STAGES_SMALL = 8) forces the opt-in path and the maximum L1/shared carveout, and the driver must reconfigure the SM's shared-memory partition at every launch if the preceding work (the harness' cache flush) used a different one. Anything <= 49,152 B is served by the default configuration.
Depth is NOT what is keeping m1 at 779 GB/s: round 0 reached 781.7 GB/s with 4 stages, round 1 with 6 stages gave 0.04294, round 12 with 8 stages gave 0.04291 - flat. And the Little's-law requirement at 780 GB/s with ~700 ns of latency is ~0.55 MB of bytes in flight, which even the smallest depth below satisfies.

THE CHANGE - for the m <= 16 instantiations only, use 3 stages so the kernel fits under the default 48 KB limit.
- STAGES_SMALL: 8 -> 3. Shared memory per stage for (1,8,8,*) is A 256 + B 512 + S 16 = 784 int4 = 12,544 B, so 3 stages = 37,632 B (<= 49,152 B). Keep using the existing constexpr smem_bytes<1,8,8,3>() for BOTH cudaFuncSetAttribute and the <<<...>>> launch argument, for both CALL_IF(1,8,8,-1) and CALL_IF(1,8,8,8).
- Nothing else changes for that instantiation: same thread_m/n/k blocks, same grid rule blocks = min(prob_n/thread_n, sms) = 86, same A-first order (b_first is false there), same B repack and addressing, same scale fetch, same reductions.
- Do NOT change the m > 16 instantiations: (2,8,8,8) 4 stages / 66,560 B, (3,8,8,8) 4 / 82,944 B, (4,8,8,8) 4 / 99,328 B, b_first = true, everything as in round 12.

WHY 3 STAGES IS CORRECT (verify, do not "fix" it)
The pipeline's invariants hold for any stages >= 2; the code comment about "even length" refers to the k%2 register double-buffer, and b_sh_wr_iters stays 2, so the parity is unchanged:
- At pipe q, fetch_to_shared issues the copies for tile q+stages-1 into slot (q+stages-1) % stages == (q-1) % stages. The last read of that slot was at pipe q-1, and the barrier in wait_for_stage at pipe q-1 separates those reads from this write.
- wait_for_stage uses cp_async_wait<stages - 2> = wait_group(1), so after the wait at pipe q every group issued at pipe <= q-1 has completed; the group issued at pipe q (tile q+2, slot (q+2)%3) is the only one allowed to be outstanding, and it is not read until pipe q+2, by which time two more waits have completed it.
- start_pipes issues 2 groups (i = 0,1) for tiles 0,1 into slots 0,1, then wait_group(1) guarantees tile 0 is in slot 0 before fetch_to_registers(0, 0).
- The outer-loop restart stays aligned because exactly `stages` tiles are consumed per outer iteration and a_gl_rd advances by `stages`; the A tile index is base + pipe, which is continuous across iterations.
So: no change to the ring indexing, the fetch_to_registers slot expression, the call sites, the fences, or wait_for_stage. Only the stage count and its smem constant change.

KEEP UNCHANGED: the literal kernel name `w4a16_gemm_kernel`, both interfaces, the round-7 B repack and its five addressing lines, thread_k = thread_n = 128, blocks = min(prob_n/thread_n, sms), b_first and the three-lambda fetch_to_shared, the scale layout and fetch, the patch-barrier lines, thread_block_reduce / global_reduce / write_result, and one cudaLaunchKernel per timed call. No __launch_bounds__.

PITFALLS
- b_sh_wr_iters must stay 2 (it does: b_sh_stage 512 / b_sh_wr_delta 256). If it became 1, the `if (k == b_sh_wr_iters - 2)` fetch would never fire and the kernel would hang. Do not change thread_n or thread_k.
- Do not "round up" STAGES_SMALL to 4 to be safe: 4 stages is 50,176 B, i.e. above the default limit, which would defeat the whole experiment.
- Do not touch the m > 16 stage counts, and do not change the m=33 or correctness-only paths.
- You cannot compile or profile. In your summary, state the exact dynamic smem and stage count for each of the five reachable instantiations, confirm 37,632 B for (1,8,8,*) and that both entries in the CALL_IF list use it, and confirm b_sh_wr_iters = 2.