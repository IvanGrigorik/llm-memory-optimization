Base: round 13. Start from round 13's kernel.cuh VERBATIM. This round is a clean rollback of both round-15 changes plus one very small, independently justified m64 change. Do not invent anything else.

EVIDENCE
Best measured products of the three timed times so far:
  round 7  0.04221 / 0.04301 / 0.04710   (prod 8.551e-5)
  round 10 0.04290 / 0.04301 / 0.04614   (prod 8.513e-5)
  round 13 0.04258 / 0.04301 / 0.04622   (prod 8.465e-5)   <- best, keep this
  round 15 0.04301 / 0.04301 / 0.04915   (prod 9.092e-5)
Round 15 applied two changes and lost on both counts: the `.L2::256B` prefetch qualifier cost m1 0.43 us (0.04258 -> 0.04301; m1 uses (1,8,8,8), whose stage count was NOT changed in round 15, so the hint is the only thing that touched m1), and dropping (4,8,8,8) from 4 to 3 stages cost m64 2.93 us (0.04622 -> 0.04915). Both are reverted.

ROLLBACK ITEMS (do exactly this, nothing more)
1. cp_async4_stream: remove `.L2::256B` and restore round 13's exact instruction text
   "   cp.async.cg.shared.global.L2::cache_hint [%0], [%1], %2, p;\n"
   Keep createpolicy.fractional.L2::evict_first, .cg, the 16-byte size and the constraints as in round 13.
2. (4,8,8,8): back to 4 stages, SMEM_K128_M4 = smem_bytes<4,8,8,4>() = 99,328 B, passed to both cudaFuncSetAttribute and the <<<>>> launch. Delete STAGES_K128_M4 = 3 if it was added.
3. Confirm (1,8,8,-1)/(1,8,8,8) stay at 3 stages / 37,632 B, (2,8,8,8) at 4 / 66,560 B, (3,8,8,8) at 4 / 82,944 B, thread_block_reduce in round 13's per-m_block form.

THE ONE NEW CHANGE - stop re-loading the scale fragment for every k sub-tile (m > 16 only, in effect)
In fetch_to_registers, the scale load
    reinterpret_cast<int4*>(&frag_s[k % 2])[0] = sh_s_stage[s_sh_rd];
is issued once per k sub-tile, i.e. b_sh_wr_iters = 2 times per 128-wide k tile, although for every reachable instantiation g = group_blocks/thread_k_blocks = 1, so `sh_s_stage` (which is `sh_s + s_sh_stage * (g * (pipe / g))` = `sh_s + s_sh_stage * pipe`) and the group it belongs to are the same for both sub-tiles. Move it out of the sub-tile loop: load it once per pipe, into a dedicated `FragS frag_s_cur;` (or reuse `frag_s[0]`/`frag_s[1]` consistently), and use that in matmul instead of `frag_s[k % 2]`. Two constraints:
- matmul currently reads `frag_s[k % 2][j]` in two places; change them to the single loaded fragment. Do not change the mma calls, the dequant, or the double-buffered `frag_b_quant`/`frag_a`.
- The load must still happen AFTER the barrier of wait_for_stage for that pipe (i.e. in the same place the k = 0 iteration does it now) and the fragment must not be overwritten until that pipe is done. Simplest safe form: keep the load where it is for k = 0 only (`if (k == 0) ...`) and let both sub-tiles use it. If you find this cannot be done without touching the double-buffer parity of frag_a/frag_b_quant, abandon it, keep round 13's code for fetch_to_registers, and say so in your summary - I would rather have a clean round-13 restore than a broken one.

KEEP UNCHANGED: the literal kernel name `w4a16_gemm_kernel`, both interfaces, b_first = (thread_m_blocks > 1) and the three-lambda fetch_to_shared, the round-7 B repack and its five B-addressing lines, thread_k = thread_n = 128, blocks = min(prob_n/thread_n, sms), the patch-barrier lines, global_reduce / barrier_acquire / barrier_release, write_result, one cudaLaunchKernel per timed call, no __launch_bounds__.

PITFALLS
- Do not re-add any L2 prefetch qualifier and do not change any stage count other than the (4,8,8,8) revert.
- The scale fragment change must not alter the number or placement of __syncthreads() calls.
- You cannot compile or profile. In your summary: paste the final cp_async4_stream text, give the stage count + smem for all five reachable instantiations, state whether the scale-hoist was applied or abandoned (and why), and confirm by diff against round 13 that, apart from the scale hoist, the file is identical.