Base: round 10 (best measured geomean so far: 0.04290 / 0.04301 / 0.04614). Start from round 10's kernel.cuh verbatim. Do NOT carry over anything from round 11. Only kernel.cuh changes, and the round-11 big-m branch must be gone.

WHY WE GO BACK
Round 11 (thread_m_blocks 4 -> 2, 172 blocks, 6 stages for (2,8,8,8)) cost m64 0.04614 -> 0.06042 ms, a 31% regression, while m1/m16 were untouched. Doubling the block count doubled the B traffic that has to be re-read (two m-blocks per column strip read the same 22.54 MB of weights, and 172 concurrent readers thrash the 96 MB L2 window that made it a hit before), and the smaller A tile did not pay for it. That idea is closed: do not change thread_m_blocks, the block count, or the stage count of (4,8,8,8) again.

THE ONE CHANGE THIS ROUND - raise the B prefetch depth of the m <= 16 instantiation from 4 to 6 groups.
For (1,8,8,-1) / (1,8,8,8) one stage is A 4,096 B + B 8,192 B + S 256 B = 12,544 B, so STAGES_SMALL = 8 gives 8 * 12,544 = 100,352 B, which is <= 101,376 B (opt-in cap) and 100,352 + 1,024 driver = 101,376 <= 102,400 B per SM, so it still runs 1 block/SM. Set STAGES_SMALL = 8 (it is currently 6, i.e. 75,264 B) and let the existing constexpr smem_bytes<>() / set_smem_attr<>() path use the new size for BOTH cudaFuncSetAttribute and the launch argument. Change nothing else for that instantiation: same thread_m/n/k blocks, same grid rule `blocks = min(prob_n/thread_n, sms)` = 86, same A-first order (b_first is false there), same B repack, same addressing.
Effect: bytes in flight per block go from (6-2)*8,192 = 32 KB to (8-2)*8,192 = 48 KB, and across the 86 blocks from 2.8 MB to 4.1 MB, at no cost in occupancy. m1's kernel is 29.89 us at 779 GB/s = 85.7% of the ncu DRAM peak against a 29.1 us floor at the same efficiency, so this is the only remaining stall to attack on the shape that carries the most weight in the geomean (m1 and m16 are 2 of 3 timed cases and they share this instantiation).

ALSO, exact rollback items (check each):
- Delete the round-11 `if (prob_m > 32 && prob_m % 32 == 0 && ...)` branch in marlin_cuda and restore the single loop over `i += 4` with thread_m_blocks = 4 for prob_m > 16, `blocks = min(prob_n / thread_n, sms)`, prob_m passed unchanged.
- STAGES for (4,8,8,8) back to 4 (99,328 B); (2,8,8,8) and (3,8,8,8) back to 4 as well.
- Keep round 10's b_first = (thread_m_blocks > 1) and its three-lambda fetch_to_shared exactly as they are (round 10 measured better than round 11's straight-line version on m1: 0.04290 vs 0.04301). Do not re-refactor that lambda structure this round.
- Keep everything else from round 10: the round-7 B repack and five B-addressing lines, thread_k = thread_n = 128, the scale layout and fetch, the patch-barrier lines, thread_block_reduce / global_reduce / write_result, the literal kernel name, both interfaces, one cudaLaunchKernel per timed call.

PITFALLS
- 100,352 B must be passed to BOTH cudaFuncSetAttribute and the <<<...>>> launch for (1,8,8,-1) and (1,8,8,8); if the attribute is left at the old 75,264 B the launch fails or silently under-reserves. Both entries in the CALL_IF list must get the new SMEM constant, and set_smem_attr must be called with the same value for each.
- Do not raise (4,8,8,8) stages: at 99,328 B it has no room, and round 8/11 showed that squeezing the A ring to buy B depth loses.
- Do not add __launch_bounds__; 130 registers/thread keeps 1 block/SM, and capping would spill.
- Do not touch the prob_m = 33 path or any correctness-only shape.
- You cannot compile or profile. In your summary: paste the final shared-memory sizes and stage counts for all five reachable instantiations, confirm the round-11 branch is deleted, and confirm the only intended difference from round 10 is STAGES_SMALL 6 -> 8 plus its smem constant.