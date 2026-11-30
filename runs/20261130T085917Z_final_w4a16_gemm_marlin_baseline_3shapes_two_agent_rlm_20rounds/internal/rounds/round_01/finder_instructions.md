Base: round 0 (Marlin). Only kernel.cuh changes. Scope of this round: the two small-m timed shapes (m=1 and m=16), which both select thread_k=128 / thread_n=128 and therefore the `CALL_IF(1, 8, 8, GROUP_BLOCKS)` instantiation of `w4a16_gemm_kernel`. Leave the prob_m > 16 path (m=64 uses 4,16,4) functionally unchanged.

MEASUREMENTS THAT DRIVE THIS (round-0 profile, m=1, n=11008, k=4096):
- DRAM is already at 98.8% of the achievable peak *during SM-active cycles* (781.7 GB/s over 23.29 MB, 85.9% of the 910 GB/s ncu peak, and SM active cycles are only 87% of elapsed). So the steady-state stream is fine; the loss is (a) 4 of the 142 blocks get zero work, (b) an imbalanced stripe split, (c) a cross-block reduction chain at the end of every block.
- `barrier_acquire`/`global_reduce`/`barrier_release` run because `iters = ceildiv(k_tiles*n_tiles, 142) = 20 < k_tiles = 32`, so every 128-column strip of B is split over 2-4 blocks (`slice_count > 1`): 120 `red.relaxed.gpu` ops, 11 membar stall samples, a hot `while (state != count)` spin, plus an extra FP16 C round-trip through L2.
- Top stall is barrier: 9559 of 25800 warp samples; `smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active = 8.84`. Only `stages-2 = 2` cp.async groups (24 KB/block) are in flight, and one stage costs ~4000 cycles of DRAM time, so the `cp_async_wait<stages-2>` + `__syncthreads()` in `wait_for_stage` repeatedly drains the request stream.

CHANGE 1 - one whole n-column strip per block for prob_m <= 16 (remove all cross-block exchange).
In `marlin_cuda` the grid is `int blocks = sms;`. Make it:
    int blocks = sms;
    if (prob_m <= 16) { int nt = prob_n / thread_n; blocks = nt < sms ? nt : sms; }
For n=11008 this gives 86 blocks and `iters = ceildiv(k_tiles*n_tiles, gridDim.x) = ceildiv(32*86, 86) = 32 = k_tiles`, so `init_slice()` yields `slice_row = 0`, `slice_col_par = blockIdx.x`, `slice_count = 1`, `slice_idx = 0` for every block. Consequences: `global_reduce` is never executed, `barrier_acquire`/`barrier_release` never run, no lock traffic, no fence, no spin, `write_result()` alone produces the strip, and every block does exactly k_tiles tiles (no dead blocks). Verify by reasoning on the numbers above, not by adding a runtime check. Keep the whole slice/stripe bookkeeping in the kernel as is (it now degenerates to a single slice) and keep the `locks` workspace allocation (it simply goes unused). Do not touch the `parallel > 1` path.

CHANGE 2 - deepen the pipeline for that same instantiation.
Give `CALL_IF` an extra parameter for the stage count and use 6 stages for `(1, 8, 8, *);` keep 4 for the other instantiations. Shared memory needed for the (1,8,8) case: 6*(256 + 512)*16 + 6*16*16 = 75,264 B, so keep the existing 96 KB `cudaFuncSetAttribute` value. The pipeline code is already generic in `stages` (`cp_async_wait<stages-2>`, the `slice_iters >= stages` predicate, `a_gl_rd += a_gl_rd_delta_o*stages`), so change nothing else there. This raises in-flight bytes from 2 groups (24 KB/block) to 4 groups (48 KB/block) and removes most of the barrier stall.

CHANGE 3 - hoist the launch-attribute setup out of the timed path.
`cudaFuncSetAttribute(...MaxDynamicSharedMemorySize, SHARED_MEM)` is executed on every call, before the launch, i.e. inside the timed region. Guard it per instantiation with a function-local `static bool done = false;` (or set the attributes for the used instantiations once in `prepare_w4a16_weights`). It must depend only on the compile-time config, never on x/m/n/k, and must not carry any data between calls.

KEEP UNCHANGED: the literal kernel name `w4a16_gemm_kernel`, both interfaces, the packing in `prepare_w4a16_weights`, the packed B/scale layouts, thread_k/thread_n selection, the CALL_IF list, the group-size handling.

PITFALLS / CHECKS
- `iters` must stay a multiple of `group_blocks/thread_k_blocks` (the existing rounding does this; for the (1,8,8) case the ratio is 1 and iters must come out exactly 32).
- Do not add `__launch_bounds__`: 130 registers already cap the kernel at 1 block/SM, and capping would spill. The profile shows 0 spill requests - keep it that way and tell me the final register count.
- Correctness cases with prob_m <= 16 also take the new grid: (1,256,128) -> 2 blocks, (3,512,256) -> 4, (16,768,1024) -> 6; each still gets slice_count = 1. All cases must pass.
- If the kernel ends up slower, do not silently revert both changes; report which of change 1 / change 2 you would drop and why.
- Report per-shape times (m=1, m=16, m=64) in your summary, since I can only see the m=1 number in the round table.