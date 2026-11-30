Base: round 16 (best measured: 0.04211 / 0.04301 / 0.04608). Start from round 16's kernel.cuh VERBATIM. Only kernel.cuh changes. This round attacks the one term that is still large and that we can touch: the per-call launch path. It changes NO math, NO indexing, NO pipeline structure.

WHY THIS AND NOTHING ELSE
Round 16's ncu profile: the m1 kernel is 28.96 us and reads 23.28 MB at 804 GB/s = 88.4% of the 910 GB/s peak - a new high (round 0 was 85.9%, round 7 85.7%, round 18's grid-lockstep layout ~88%), so the kernel is at the DRAM ceiling; the tensor pipe is at 12.7%; the top stall is long_scoreboard on the dequant/scale path, i.e. the memory system being the limit. The harness measures 42.11 us for that same call, so ~13.2 us (31%) is per-call cost outside the kernel, and the only piece of it we control is how the kernel is launched. Round 13 showed this is real: shrinking the m<=16 kernel from 100,352 B to 37,632 B of dynamic shared memory - a launch-configuration change only - bought 0.33 us on m1. Take the rest of that path away for the two instantiations that can afford it.

THE CHANGE - launch the m <= 16 kernels with STATIC shared memory (no dynamic smem, no opt-in attribute)
The (1,8,8,-1) and (1,8,8,8) instantiations need only 3 * (A 4,096 + B 8,192 + S 256) = 37,632 B, which is below the 49,152 B static limit, so their shared array can be sized at compile time and the launch needs no cudaFuncSetAttribute and no dynamic shared memory at all.
1. In the kernel body, replace `extern __shared__ int4 sh[];` with:
     constexpr int sh_int4 = stages * (a_sh_stage + b_sh_stage + s_sh_stage);      // 2352 for (1,8,8,*)
     constexpr int sh_static_int4 = (sh_int4 * 16 <= 49152) ? sh_int4 : 0;         // 0 for (2/3/4,8,8,8)
     __shared__ int4 sh_static[sh_static_int4 > 0 ? sh_static_int4 : 1];
     extern __shared__ int4 sh_dyn[];
     int4* sh = (sh_static_int4 > 0) ? sh_static : sh_dyn;
   All the existing code uses `sh` already (sh_a/sh_b/sh_s are derived from it and the reduction reuses `sh[]`), so nothing else in the kernel changes. Verify that the compiler sees `sh_int4*16 = 37,632 <= 49,152` for (1,8,8,*) and picks the static path, and `= 99,328 > 49,152` for (4,8,8,8) (plus 66,560 for (2,8,8,8) and 82,944 for (3,8,8,8)), which stay on the dynamic path. The 16 B `sh_static` array that the big instantiations still declare is harmless.
2. In CALL_IF, pass `SMEMB_STATIC` = 0 to the launch and to cudaFuncSetAttribute for the (1,8,8,-1) and (1,8,8,8) entries, and keep 66,560 / 82,944 / 99,328 as today for the other three. Skip the cudaFuncSetAttribute call entirely when the value is 0 (a static-smem kernel needs no opt-in). Concretely: give set_smem_attr an early `if (bytes == 0) return;` and add a per-instantiation constant `SMEM_SMALL = 0`.
3. Additionally pin the L1/shared carveout once, in prepare_w4a16_weights, next to the existing set_smem_attr calls:
     cudaFuncSetAttribute(w4a16_gemm_kernel<THREADS,1,8,8,STAGES_SMALL,-1>, cudaFuncAttributePreferredSharedMemoryCarveout, 67);
     cudaFuncSetAttribute(w4a16_gemm_kernel<THREADS,1,8,8,STAGES_SMALL, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, 67);
     cudaFuncSetAttribute(w4a16_gemm_kernel<THREADS,4,8,8,4,8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
   (67% is the smallest setting that covers 37,632 B on the 100 KB ladder; the m>16 kernel needs the full carveout.) These are per-instantiation constants, set once, and carry no data between calls.

KEEP UNCHANGED: everything else from round 16 - the literal kernel name `w4a16_gemm_kernel`, both interfaces, the three-lambda fetch_to_shared with b_first, the round-16 hoisted scale fragment `FragS frag_s_cur[4]` loaded once per pipe, stages (3 for (1,8,8,*), 4 for (2/3/4,8,8,8)), thread_k = thread_n = 128, blocks = min(prob_n/thread_n, sms), the round-7 B repack and its five B-addressing lines, the scale layout, the patch-barrier lines, thread_block_reduce, global_reduce, write_result, one cudaLaunchKernel per timed call, no __launch_bounds__, no L2 prefetch qualifier.

PITFALLS
- If the static array form does not compile for any reason, do NOT improvise a different structure: keep round 16's `extern __shared__` for all instantiations and apply only item 3 (the carveout pinning), and say so clearly in your summary.
- `sh` must remain the single pointer the rest of the kernel uses; do not introduce a second alias that the compiler could keep in different address spaces.
- The reduction (`thread_block_reduce`) and `write_result` reuse `sh[]`; they must see the same buffer, so they must keep using `sh`.
- Do not change the stage counts or the smem sizes themselves, and do not touch the m=33 or correctness-only paths.
- You cannot compile or profile. In your summary: state for each of the five reachable instantiations whether it uses static or dynamic shared memory and the exact byte count, confirm the launch passes 0 dynamic smem for (1,8,8,-1)/(1,8,8,8), and paste the final declarations of sh_static/sh_dyn/sh plus the modified CALL_IF/set_smem_attr.