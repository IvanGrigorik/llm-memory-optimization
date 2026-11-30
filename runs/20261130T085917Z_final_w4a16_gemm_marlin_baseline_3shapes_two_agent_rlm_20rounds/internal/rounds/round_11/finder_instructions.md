Base: round 10. Only kernel.cuh changes. Scope: ONLY the prob_m > 16 path when prob_m is a multiple of 32 and > 32 (i.e. the timed m=64 shape and the (64,2048,4096) correctness shape). The prob_m <= 16 instantiations, the (3,8,8,8) shape and everything else must stay as they are. This is a structural change to how m is split across blocks, not a tuning tweak.

DIAGNOSIS (measured)
m64 = 0.04614 ms with the 4-stage (4,8,8,8) tile. Its kernel is ~34 us against a 32.3 us DRAM floor at the 779 GB/s that m1 actually achieves, while m1 is at 29.89 us against a 29.1 us floor - so m64 runs at ~80% of the same DRAM efficiency as m1, and the difference is prefetch depth: with thread_m_blocks=4 one stage is A 16,384 B + B 8,192 B + S 256 B, so only 2 B groups (16 KB per block, 1.4 MB across the 86 blocks) are in flight, versus 4 B groups (32 KB) for the m1 tile. A's ring cannot be made shallower than B's (both share one cp.async commit-group sequence, and a buffer read every iteration needs `stages` slots - that is exactly why round 8 failed), so the only way to deepen B is to make the A tile smaller: halve thread_m_blocks.

THE CHANGE
1. In marlin_cuda, add a new first branch for the big-m case, before the existing `for (int i = 0; i < tot_m_blocks; i += 4)` loop:
     if (prob_m > 32 && prob_m % 32 == 0) {
       const int n_strips = prob_n / thread_n;          // 86 for n = 11008
       const int par = prob_m / 32;                     // 2 for m = 64
       int blocks = n_strips * par;                     // 172  (deliberately more than sms)
       // launch ONE kernel: pass prob_m UNCHANGED; the kernel derives
       // parallel = prob_m / (16 * thread_m_blocks) = 2 and sets prob_m = 32 itself.
       -> dispatch thread_m_blocks = 2, thread_n_blocks = 8, thread_k_blocks = 8, group_blocks = 8
          with `blocks` as the grid and the existing A_ptr/B_ptr/C_ptr/s_ptr/locks;
       return 0;
     }
   Keep the existing loop and its CALL_IF chain untouched for every other shape (prob_m 1..32 and the non-multiple-of-32 case such as 33). Do not change thread_k/thread_n selection, the `blocks = min(prob_n/thread_n, sms)` rule used by the other shapes, or the parallel/thread_m_blocks logic inside the kernel.
2. Give the (2,8,8,8) instantiation 6 stages instead of 4 and its own shared-memory size: 6 * (A 8,192 + B 8,192 + S 256) = 99,840 B (the existing constexpr smem_bytes<>() helper already computes this from TM/TN/TK/ST - just use STAGES = 6 for (2,8,8,8)). 99,840 B is under the 101,376 B opt-in cap and 99,840 + 1,024 driver <= 102,400 B per SM, so it stays 1 block/SM. Set the attribute for (2,8,8,8) with 6 stages in prepare_w4a16_weights as well.

WHY IT IS CORRECT - I simulated the kernel's own stripe math; verify these numbers before compiling:
- The kernel receives prob_m = 64, thread_m_blocks = 2, so `parallel = 64 / 32 = 2`, `prob_m = 32`. iters = ceildiv(k_tiles * n_tiles * parallel, gridDim.x) = ceildiv(32 * 86 * 2, 172) = 32 = k_tiles.
- For every bid in 0..171: slice_row = (32*bid) % 32 = 0, slice_col_par = (32*bid)/32 = bid, so slice_iters = 32 and slice_count = 1 (col_first = 32*bid, col_off = 0). No block enters barrier_acquire / global_reduce / barrier_release, and all 172 blocks do exactly 32 tiles. Same for (64,2048,4096): n_tiles = 16, par = 2, blocks = 32, iters = 32, slice_count = 1.
- For bid >= 86 the kernel's existing `slice_col_par >= n_tiles` branch advances A by (bid/86) * 16*thread_m_blocks*prob_k/8 int4 = 256 KB (rows 32..63) and C by 32 rows * n * 2 B, then sets slice_col = bid % 86. That is exactly the second half of the m range, so no extra work is needed on the host beyond passing `blocks`.
- A per block halves to 256 KB, so total A traffic through L1/L2 is unchanged (172 * 256 KB = 86 * 512 KB = 44 MB); B traffic is unchanged (each strip still read once per m-block: 2 * 22.54 MB of L2/DRAM reads, but both m-blocks of a strip read the same B bytes and 22.54 MB still fits in the 96 MB L2, so DRAM traffic for B stays 22.54 MB - that is already the case today with 86 blocks).
- In-flight B rises from 16 KB to 32 KB per block and from 1.4 MB to 5.6 MB across the grid, at the same 32-k-tile, zero-reduction schedule.

KEEP UNCHANGED: the round-7 B repack and the five B-addressing lines, thread_k = thread_n = 128, the (1,8,8,-1)/(1,8,8,8) instantiations with STAGES_SMALL = 6 and 75,264 B, the (3,8,8,8) instantiation, the scale layout and fetch, the patch-barrier source lines, thread_block_reduce / global_reduce / write_result, the literal kernel name, both interfaces, and the one-cudaLaunchKernel-per-call launch path.

ALSO (small, same round): in fetch_to_shared, write the two orders as literal duplicated straight-line code instead of the three lambdas, i.e.
    if (pred) { if (b_first) { <B block> <S block> <A block> } else { <A block> <B block> <S block> } }
  with the B loop, the scale copy and the A loop written out in full in both branches. Round 7 (straight-line, A first) measured m1 = 0.04221 while round 10 (lambdas, A first for m <= 16) measured 0.04290, and the only difference is this factoring; duplicating the code removes any chance that the extra lambdas changed instruction scheduling for the m <= 16 instantiation. Keep b_first = (thread_m_blocks > 1) as it is.

PITFALLS
- Do not pass a modified prob_m to the kernel from the host for the new branch: pass the real prob_m (64) and let the kernel's own `parallel` logic split it, otherwise rows 32..63 are never written or C is written twice.
- `blocks` = 172 is larger than the 142 SMs on purpose; do not clamp it to sms and do not route it through the old `blocks = min(...)` rule.
- Do not use this branch for prob_m = 33 (33 % 32 != 0) or for prob_m <= 32; those must keep the existing path, which handles padding.
- Keep `if (thread_m_blocks == 2 ...)` dispatch consistent with the existing CALL_IF list so (2,8,8,8) at 6 stages is what actually launches; verify the smem attribute is set for that same instantiation and stage count.
- Do not add __launch_bounds__; (2,8,8,8) should need well under 130 registers (64 accumulators) and must not spill.
- You cannot compile or profile. In your summary: paste the new marlin_cuda branch, state blocks/prob_m/parallel/iters for (64,11008,4096) and (64,2048,4096), the final smem for (2,8,8,8), and confirm the prob_m <= 16 and prob_m = 33 paths are unchanged.