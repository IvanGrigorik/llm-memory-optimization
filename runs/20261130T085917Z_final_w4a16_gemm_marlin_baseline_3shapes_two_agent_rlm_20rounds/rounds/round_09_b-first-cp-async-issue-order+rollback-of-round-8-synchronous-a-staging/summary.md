Started from round 7's kernel.cuh verbatim (nothing from round 8) and made exactly ONE change: the statement order inside fetch_to_shared. B's cp.async (DRAM-bound, 8 KB/tile) is now issued first, then the scale copy, then A's cp.async (L2-resident, 16 KB/tile) last - all in the same commit group and the same fence, so group count, pipeline depth, slot indices and cp_async_wait<stages-2> are untouched.

Verified by diff against round 7: the only hunks are inside/above the fetch_to_shared lambda (plus 3 explanatory comment lines). No A_SLOTS, no fetch_a, no pipe%A_SLOTS, the `a_gl_rd += a_gl_rd_delta_o*(stages-1)` pre-advance, the single `fetch_to_shared((pipe+stages-1)%stages, pipe, slice_iters>=stages)` call site, `int4* sh_a_stage = sh_a + a_sh_stage*pipe` in fetch_to_registers, sh_a=sh / sh_b=sh_a+stages*a_sh_stage / sh_s=sh_b+stages*b_sh_stage, the register-path ldsm4/B-fragment order, B repack and the 5 B-addressing lines are all round 7 as-is. No __launch_bounds__.

Stages/smem per instantiation (thread_k=thread_n=128 everywhere, threads=256):
(1,8,8,-1) and (1,8,8,8): STAGES_SMALL=6, per stage A 256 + B 512 + S 16 int4 = 12,544 B -> 75,264 B
(2,8,8,8)/(3,8,8,8)/(4,8,8,8): STAGES_K128=4, per stage 1024+512+16 = 1,552 int4 = 24,832 B -> 66,560 / 82,944 / 99,328 B
