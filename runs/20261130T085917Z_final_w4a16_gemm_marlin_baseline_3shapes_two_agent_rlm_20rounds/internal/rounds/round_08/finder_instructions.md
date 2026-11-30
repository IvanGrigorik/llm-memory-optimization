Base: round 7 (fastest). Only kernel.cuh changes. Scope: how the A tile is staged, plus the stage count of the (4,8,8,8) instantiation. Everything else - the round-7 B layout and its 5 addressing lines, thread_k/thread_n = 128/128, the grid rule blocks = min(prob_n/thread_n, sms), the scale layout and fetch, dequant/mma, the reductions, write_result, prepare's repack, both interfaces - stays byte-identical.

DIAGNOSIS (measured, round 7 + its ncu profile at m1)
- m1 = 0.04221, m16 = 0.04301, m64 = 0.04710 ms. The m1 kernel is 29.89 us, reads 23.29 MB at 779.4 GB/s = 85.7% of peak, tensor pipe 12.3%, SM busy 92.6% of its active window. m16 matches m1 to the last digit and round 0 already reached the same 85.9% with 142 blocks, so 85.7% is this GPU's DRAM efficiency ceiling for a read-only stream and m1/m16 are finished. Do not try to speed them up.
- m64 is the outlier: it moves 25.18 MB and needs only 5.77 GFLOP (16 us of tensor time on 86 SMs), so its floor is 32.3 us + the ~12.3 us fixed per-call cost = ~44.6 us, but it runs 47.10 us - its DRAM efficiency is ~80%, not 85.7%. The reason is in-flight depth: for the (4,8,8,8) tile one stage is A 16,384 B + B 8,192 B + scales 256 B, so with `stages = 4` the whole shared budget is spent on 4 x 24.8 KB and only `stages-2 = 2` B groups (16 KB of the 22.5 MB weight stream) are in flight per block. B is 89% of m64's traffic; A is a 512 KB read shared by all 86 blocks and always an L2 hit. A does not need a deep ring - it is stealing 4 of the 6 stage slots.

CHANGE 1 - take A out of the cp.async ring: stage it synchronously into 2 slots with ld.global -> st.shared.
Give A its own 2-slot ring and prefetch distance 1 (A is an L2 hit, ~200-300 cycles, hidden inside one k tile), so the whole `stages` budget goes to B.
- Layout (all constexpr):
    constexpr int A_SLOTS = 2;                     // requires `stages` to be EVEN
    int4* sh_a = sh;                               // 2 * a_sh_stage
    int4* sh_b = sh_a + (A_SLOTS * a_sh_stage);    // stages * b_sh_stage
    int4* sh_s = sh_b + (stages * b_sh_stage);     // stages * s_sh_stage
- Shared size per instantiation becomes A_SLOTS*a_sh_stage + stages*(b_sh_stage + s_sh_stage) (int4), i.e. 58,880 B for (1,8,8,8) and 83,456 B for (4,8,8,8) with stages = 6 (see CHANGE 2). Keep using the existing constexpr smem_bytes<>() helper for both cudaFuncSetAttribute and the launch argument.
- In fetch_to_shared, replace the A cp.async loop with a synchronous load+store to slot `a_slot`, where the tile fetched is `a_tile`:
    if (a_pred) {
      int4* sh_a_stage = sh_a + a_sh_stage * a_slot;
      #pragma unroll
      for (int i = 0; i < a_sh_wr_iters; i++) {
        int4 v = a_sh_wr_pred[i] ? A[a_gl_rd_delta_i * i + a_gl_rd + a_gl_rd_delta_o * a_tile]
                                 : make_int4(0, 0, 0, 0);
        sh_a_stage[a_sh_wr_trans[i]] = v;
      }
    }
  Keep the B loop, the scale copy and the trailing cp_async_fence() exactly as they are. Give fetch_to_shared two extra parameters (a_slot, a_tile) or add a separate `fetch_a(int a_slot, int a_tile, bool a_pred)` helper called right before it - your choice, but the store must happen before wait_for_stage()'s __syncthreads so it is visible to the other warps.
- Call sites:
    start_pipes:  for (int i = 0; i < stages - 1; i++) {
                    fetch_to_shared(i, i, i < slice_iters);            // B + scales, unchanged
                    if (i < A_SLOTS) fetch_a(i, i, i < slice_iters);    // A(0)->slot0, A(1)->slot1 only
                  }
                  then REMOVE `a_gl_rd += a_gl_rd_delta_o * (stages - 1);`  (A is now only 1 tile ahead, so the window base must not be pre-advanced).
    main loop:    fetch_to_shared((pipe + stages - 1) % stages, pipe, slice_iters >= stages);
                  fetch_a((pipe + 1) % A_SLOTS, pipe + 1, slice_iters >= 2);
  Leave `a_gl_rd += a_gl_rd_delta_o * stages;` after the pipe loop unchanged, and leave the `if (slice_iters) { a_gl_rd = ...; ... start_pipes(); }` restart unchanged.
- Reads: in fetch_to_registers change `int4* sh_a_stage = sh_a + a_sh_stage * pipe;` to `... * (pipe % A_SLOTS);` (or leave it as `* pipe` and let A_SLOTS be 2 only if you also mask; be explicit).
- wait_for_stage() keeps `cp_async_wait<stages - 2>()` and __syncthreads() - unchanged.

WHY IT IS CORRECT (these invariants must hold; verify each in your summary)
- slot(pipe) = pipe % 2 is the read slot; the store at ring index `pipe` writes slot (pipe+1) % 2, which is the slot the NEXT ring iteration reads, and the previous __syncthreads already guaranteed every warp finished reading that slot at iteration pipe-1. This is why `stages` must be EVEN (6): at pipe = stages-1 the store goes to slot 0, which is exactly the slot read at the next window's pipe = 0.
- A store target tile = pipe+1 at address a_gl_rd + a_gl_rd_delta_o*(pipe+1); at pipe = stages-1 that address equals (new a_gl_rd) + 0 after the post-loop `+= stages` advance - the same tile the next window reads at pipe 0. Removing the start_pipes pre-advance is what makes this consistent; leaving it in place would make every tile read the wrong A.
- Predicate `slice_iters >= 2` only suppresses loads of tiles that do not exist and are never read.

CHANGE 2 - raise the B ring for the big-m instantiation.
Use stages = 6 for (2,8,8,8), (3,8,8,8) and (4,8,8,8) (was 4), and keep stages = 6 for (1,8,8,-1)/(1,8,8,8). Shared: (4,8,8,8) = 2*1024 + 6*(512+16) = 5216 int4 = 83,456 B; (1,8,8,8) = 2*256 + 6*(512+16) = 3680 int4 = 58,880 B. B groups in flight go from 2 to 4 for m64 (16 KB -> 32 KB per block, the depth that already gives m1 its 85.7%), and stay at 4 for m1/m16 (32 KB, unchanged) while using 16 KB less shared memory.

KEEP UNCHANGED: the literal kernel name `w4a16_gemm_kernel`, both interfaces, the round-7 B addressing and repack, a_sh_wr_trans/a_sh_rd_trans/a_sh_wr_pred and their transform_a XOR layout, the scale fetch and its `pipe` indexing, the (1,8,8,-1) path, thread_block_reduce / global_reduce / write_result, and the one-cudaLaunchKernel-per-call launch path.

PITFALLS
- Do not use an odd `stages` with A_SLOTS = 2; the ring would alias. 6 is even.
- Do not keep the `a_gl_rd += a_gl_rd_delta_o * (stages - 1)` in start_pipes (see above). Do not change the post-loop `+= stages`.
- Do not leave the A cp.async in place as well; A must be written only by the new ld/st path.
- Do not add __launch_bounds__; (4,8,8,8) must stay at 1 block/SM with no spills. Do not change thread_n/thread_k or the grid rule.
- You cannot compile or profile. In your summary: state the new sh_a/sh_b/sh_s offsets and total dynamic smem for (1,8,8,8) and (4,8,8,8), confirm both are <= 101,376 B, paste the final fetch_a/fetch_to_shared text and the two call sites, and confirm start_pipes no longer advances a_gl_rd.