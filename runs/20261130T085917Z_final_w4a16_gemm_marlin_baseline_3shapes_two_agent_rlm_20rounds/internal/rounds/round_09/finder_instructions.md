Base: round 7 (fastest correct round). START FROM ROUND 7's kernel.cuh - you can read it - and do not carry over anything from round 8. Only kernel.cuh changes.

WHY WE GO BACK
Round 8 replaced the A cp.async ring with a synchronous ld.global -> st.shared path and raised (m,8,8,8) to 6 stages. It lost badly on all three shapes: m1 0.04221 -> 0.04506, m16 0.04301 -> 0.04813, m64 0.04710 -> 0.06451. The cause is visible in the numbers: the synchronous A store exposes the L2 latency once per k-tile (32 tiles), ~16,000 cycles = ~6 us of unhidden stall, and m1/m16 gained nothing from the deeper B ring because their DRAM efficiency (85.7%) is a hardware ceiling - round 0 reached the same 85.9% with a completely different schedule. I also re-derived the pipeline invariant: with a single cp.async commit-group sequence, a buffer read at iteration p must have been issued at iteration <= p-(stages-2), so any ring that is read every iteration needs at least `stages` slots. A therefore cannot be made shallower than B, and m64 cannot get a deeper B ring without removing A from the async sequence (which is exactly what round 8 did and why it failed). So the depth idea is closed.

WHAT THIS ROUND DOES - two things only.

CHANGE 1 - restore round 7 exactly.
Restore, byte for byte from round 7: sh_a = sh; sh_b = sh_a + stages*a_sh_stage; sh_s = sh_b + stages*b_sh_stage; the A cp.async loop inside fetch_to_shared with `a_off`; the `a_gl_rd += a_gl_rd_delta_o * (stages - 1);` line at the end of start_pipes; the single call site `fetch_to_shared((pipe + stages - 1) % stages, pipe, slice_iters >= stages);`; `int4* sh_a_stage = sh_a + a_sh_stage * pipe;` in fetch_to_registers; `cp_async_wait<stages - 2>()`; STAGES_K128 = 4 for (2,8,8,8)/(3,8,8,8)/(4,8,8,8) and STAGES_SMALL = 6 for (1,8,8,-1)/(1,8,8,8); smem_bytes<>() = ST * (A + B + S) * 16 giving 75,264 B for (1,8,8,8) and 99,328 B for (4,8,8,8). No A_SLOTS, no fetch_a, no new parameters.

CHANGE 2 - issue the DRAM-bound copies before the L2-resident ones inside fetch_to_shared.
Today fetch_to_shared issues A's cp.async instructions first and B's afterwards. At m64, A is 4 cp.async instructions per thread (16 KB per tile, always an L2 hit - the whole A slab is 512 KB and is shared by all 86 blocks) and B is 2 cp.async instructions per thread (8 KB per tile, a cold DRAM read, 89% of all traffic). Issue order therefore puts 4 L2-bound requests into the LSU/L1 queue ahead of the 2 DRAM-bound requests on every single tile. Reorder to:
    auto fetch_to_shared = [&] (int pipe, int a_off, bool pred = true) {
      if (pred) {
        int4* sh_b_stage = sh_b + b_sh_stage * pipe;
        #pragma unroll
        for (int i = 0; i < b_sh_wr_iters; i++) {
          cp_async4_stream(&sh_b_stage[b_sh_wr_delta * i + b_sh_wr], B_ptr[i]);
          B_ptr[i] += b_gl_rd_delta_o;
        }
        if (group_blocks != -1 && pipe % (group_blocks / thread_k_blocks) == 0) {
          int4* sh_s_stage = sh_s + s_sh_stage * pipe;
          if (s_sh_wr_pred) cp_async4_stream(&sh_s_stage[s_sh_wr], &s[s_gl_rd]);
          s_gl_rd += s_gl_rd_delta;
        }
        int4* sh_a_stage = sh_a + a_sh_stage * pipe;
        #pragma unroll
        for (int i = 0; i < a_sh_wr_iters; i++) {
          cp_async4_pred(&sh_a_stage[a_sh_wr_trans[i]],
                         &A[a_gl_rd_delta_i * i + a_gl_rd + a_gl_rd_delta_o * a_off],
                         a_sh_wr_pred[i]);
        }
      }
      cp_async_fence();
    };
i.e. B first, then the scales, then A, all still inside the same commit group and the same fence - the group count, the pipeline depth, `cp_async_wait<stages-2>` and every slot index are unchanged, so this cannot alter correctness or the pipeline structure. The only effect is the order in which the 16-byte copies of one group enter the memory queue, so the DRAM-bound B requests are not stuck behind 4 L2 hits.

KEEP UNCHANGED: everything else from round 7 - the B repack in prepare_w4a16_weights and the five B-addressing lines (b_gl_rd_delta_o = b_sh_stride*thread_k_blocks, b_gl_rd_delta_i = b_sh_stride*(threads/b_sh_stride), b_gl_rd, the slice_col term b_sh_stride*thread_k_blocks*k_tiles, and the post-slice recomputation of B_ptr), thread_k = 128 / thread_n = 128, blocks = min(prob_n/thread_n, sms), the scale layout and fetch, the patch-barrier source lines, thread_block_reduce / global_reduce / write_result, the literal kernel name, both interfaces, and the one-cudaLaunchKernel-per-call path.

CONTEXT so you do not "improve" the wrong thing: the m1 kernel is 29.89 us at 779 GB/s = 85.7% of the ncu DRAM peak, with 23.28 MB of traffic of which 22.54 MB is irreducible 4-bit weights; m1 and m16 are at their floor (measured 42.21 and 43.01 us = kernel + a fixed ~12.3 us per-call cost). m64's kernel is ~34.8 us against a 32.3 us DRAM floor. There is roughly 2.5 us of total headroom left, all of it in m64, so do not restructure anything: no occupancy changes, no extra stages, no grid changes, no changes to thread_k/thread_n, no synchronous copies.

PITFALLS
- Do not keep any part of round 8 (no fetch_a, no A_SLOTS, no `pipe % A_SLOTS`, no removed pre-advance). If a diff against round 7 shows a difference outside the reordered fetch_to_shared body, you have done it wrong.
- Do not reorder the loads inside the *register* path (fetch_to_registers): ldsm4 for A and the B fragment load must stay as in round 7.
- Do not add __launch_bounds__; (4,8,8,8) must stay 1 block/SM with no spills.
- You cannot compile or profile. In your summary, confirm with a diff against round 7 that the ONLY difference is the statement order inside fetch_to_shared, and paste the final fetch_to_shared text plus the shared-memory sizes and stage counts per instantiation.