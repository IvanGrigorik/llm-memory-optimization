Base: round 16 (best so far: 0.04211 / 0.04301 / 0.04608). Start from round 16's kernel.cuh VERBATIM. Only kernel.cuh changes, and this round touches the prob_m > 16 path ONLY: a wider n tile for the big-m instantiation. Do not change the m <= 16 path in any way - it is at its measured floor (kernel 29.89 us = 779 GB/s of a 910 GB/s peak, i.e. 100% of what this GPU delivers) and the measured per-call fixed cost (~12.2 us) is unchanged by anything inside the kernel.

WHY - m64 is the only shape with slack, and the gap is L2 traffic, not DRAM
Measured per-case times are now kernel + a constant ~12.2-12.5 us: m1 = 29.89 + 12.2 = 42.1, m16 = 30.5 + 12.5 = 43.0, m64 = 33.8 + 12.3 = 46.1. m64's DRAM traffic is only 24.5 MB (A 0.52 + B 22.54 + C 1.41), which at the 779 GB/s m1 achieves is 31.4 us - so m64 runs 2.4 us (7%) above its floor while m1/m16 are exactly on theirs. The difference: with thread_n_blocks = 8 every block computes all 64 rows of A for its own 128 columns, so each of the 86 blocks pulls the full 512 KB A tile through L2/L1, and A's L2 traffic (45.1 MB) is twice B's. Total L2 read traffic is 69.0 MB in 33.8 us = 2.0 TB/s, which is plausibly at or near the L2 limit on this part. Widening the n tile to 256 halves the number of blocks, and therefore halves A's L2 traffic: 43 blocks x 512 KB = 22.5 MB, total L2 46.5 MB (-33%), with DRAM traffic unchanged at 24.5 MB.

THE CHANGE
1. In marlin_cuda, use thread_n = 256 (thread_n_blocks = 16) with thread_k = 128 for prob_m > 16; keep thread_k = thread_n = 128 for prob_m <= 16. So the else branch becomes `thread_k = 128; thread_n = 256;`.
2. Keep the round-6/13 grid rule `blocks = min(prob_n / thread_n, sms)` - it now yields 43 blocks for n = 11008 (43 * 256 = 11008), 8 for n = 2048, 4 for n = 1024. Do not clamp differently and do not go back to `blocks = sms`.
3. Instantiate (2,16,8,8), (3,16,8,8), (4,16,8,8) with THREE stages, using the existing smem_bytes<>() helper for both cudaFuncSetAttribute and the launch:
   (2,16,8,8) 3 stages = 75,264 B, (3,16,8,8) = 87,552 B, (4,16,8,8) = 99,840 B - all <= 101,376 B, all 1 block/SM. Keep the (1,8,8,-1)/(1,8,8,8) entries at 3 stages / 37,632 B, and keep the old (m,16,4,*) entries (unreachable).
4. Nothing else: same three-lambda fetch_to_shared with b_first = (thread_m_blocks > 1) (true here, so B-first), same scale handling from round 16 (the hoisted per-pipe `FragS frag_s_cur[4]` load), same B repack and five B-addressing lines, same patch-barrier lines, same thread_block_reduce, same write_result, same global_reduce (never entered), no __launch_bounds__.

CONSTEXPR CHECKS - I verified these from the kernel's own formulas; confirm them before compiling
- b_sh_stride = 32*16/4 = 128 int4, b_sh_stage = 128*8 = 1024 int4, b_sh_wr_iters = 1024/256 = 4 (>= 2, so the main-loop fetch fires normally).
- a_sh_stride = 16, a_sh_stage = 16*64 = 1024 int4, a_sh_wr_iters = ceildiv(1024, 16*16) = 4, a_sh_rd_delta_o = 2*((256/32)/(16/4)) = 4, a_sh_rd_delta_i = 256. The 4 warp groups (k_groups = 2) cover the 128 k of the tile exactly: warp base 2*(warp/2) = 0,0,2,2,4,4,6,6 plus delta_o 4 over 4 sub-tiles.
- red_off = threads/b_sh_stride/2 = 256/128/2 = 1, so thread_block_reduce is a single 2-way level (3 barriers) instead of the 4-way tree with 12 barriers that (4,8,8) needs. The reduce buffer needs 4*2*b_sh_stride = 1024 int4 = 16 KB <= 99,840 B.
- Stripe math with blocks = 43, n_tiles = 43, k_tiles = 32: iters = ceildiv(32*43, 43) = 32 = k_tiles, so slice_row = 0, slice_col_par = blockIdx.x, slice_count = 1, slice_idx = 0 for all 43 blocks - no barrier_acquire / global_reduce / barrier_release, no idle blocks. Same for (64,2048,4096): n_tiles 8, blocks 8, iters 32, slice_count 1. And (33,1024,512): n_tiles 4, blocks 4, k_tiles 4, iters 4, slice_count 1.

PITFALLS
- prob_n must be divisible by 256: 11008 = 43*256, 2048, 1024 all are; the existing `prob_n % thread_n` guard covers it.
- Do not reduce stages below 3 (2 stages = no prefetch overlap) and do not try 4 (133 KB, over the cap).
- Do not change anything in the prob_m <= 16 path, including its 3-stage / 37,632 B setting and its grid rule.
- Do not add __launch_bounds__; (4,16,8,8) has 128 accumulator registers and must stay 1 block/SM without spilling.
- You cannot compile or profile. In your summary: give blocks, iters, slice_count for every correctness and timed shape, the stage count and smem for each instantiation, the values of b_sh_wr_iters / a_sh_wr_iters / a_sh_rd_delta_o / red_off for (4,16,8,8), and confirm the m <= 16 path is byte-identical to round 16.