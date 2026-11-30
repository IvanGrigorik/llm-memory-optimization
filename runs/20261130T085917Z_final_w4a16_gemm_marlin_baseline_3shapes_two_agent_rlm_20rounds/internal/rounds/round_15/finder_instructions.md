Base: round 13 (best measured product: 0.04258 / 0.04301 / 0.04622). Start from round 13's kernel.cuh verbatim. Do NOT carry over round 14's thread_block_reduce change (it cost m1 0.43 us and m64 0.85 us; the m_block loop goes back to the round-13 form). Only kernel.cuh changes, and this round is ONE instruction-level change plus one small smem revert that is being tested separately.

DIAGNOSIS - we are at the bandwidth floor, so attack request efficiency, not depth or occupancy
m1's kernel is 29.89 us for 23.28 MB at 779 GB/s = 85.7% of the ncu DRAM peak, and 22.54 MB of those 23.28 MB (96.8%) is the packed 4-bit weight stream B. Every timed shape is dominated by that same stream: 86 blocks, each reading its own 256 KB slice of B exactly once, sequentially, in 1 KB chunks (8 x 128 B per warp-group per k-tile, per block). Nothing about depth, stage count, tile shape or the reduction has moved the needle in the last four rounds (rounds 7/10/13 differ by <1.5%, which is the run-to-run noise: the same m<=16 configuration measured 0.04221 in round 7 and 0.04290 in round 10). The one thing that has never been touched is the DRAM/L2 request granularity of that stream.

THE CHANGE - add the PTX prefetch-size qualifier to the streaming cp.async
In cp_async4_stream (the helper used for B and for the scales; the A path uses cp_async4_pred and must NOT change), add `.L2::256B` after the existing cache-hint qualifier:
    asm volatile(
      "{\n"
      "   .reg .b64 p;\n"
      "   createpolicy.fractional.L2::evict_first.b64 p, 1.0;"
      "   cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], %2, p;\n"
      "}\n" :: "r"(smem), "l"(glob_ptr), "n"(BYTES)
    );
That is the documented form `cp.async.ca.shared.global{.level::cache_hint}{.level::prefetch_size} [dst], [src], cp-size{, src-size}{, cache-policy}` with cp-size = 16, so the cache-policy operand still comes last. The effect is that each 16-byte per-thread request pulls a 256-byte prefetch window into L2 instead of the default, halving the number of L2/DRAM requests for a stream that is perfectly sequential and whose every byte is consumed. Keep `.cg` (bypass L1) and keep `evict_first`, which is right for data read exactly once.
If and only if the assembler rejects the two qualifiers together, fall back to `cp.async.cg.shared.global.L2::256B [%0], [%1], %2;` with no cache policy at all (drop the createpolicy register and the trailing operand). Do not fall back to anything else, and do not change the 16-byte copy size.

SECOND (small, independently justified) - put (4,8,8,8) back to 3 stages
Round 13 measured 0.04622 for m64 at 4 stages; that path has 99,328 B of dynamic shared memory, i.e. it needs the opt-in carveout on every launch, and round 13 showed that dropping the m<=16 kernel from 100,352 B to 37,632 B (under the default 48 KB limit) was worth 0.33 us on m1 with no other change. (4,8,8,8) at 3 stages is 3 * 24,832 = 74,496 B - still above 48 KB, so this is a depth experiment, not a carveout one: with 3 stages only 1 group (8 KB) is in flight per block instead of 2 (16 KB). If you think this will lose (round 3 lost 2% going from 4 to 3 stages), say so in your summary and implement it anyway; I want the number.
Apply the stage change ONLY to (4,8,8,8). Leave (1,8,8,*) at 3 stages / 37,632 B, (2,8,8,8) at 4 / 66,560 B, (3,8,8,8) at 4 / 82,944 B, and the unreachable (m,16,4,*) entries as they are.

KEEP UNCHANGED: the literal kernel name `w4a16_gemm_kernel`, both interfaces, the three-lambda fetch_to_shared with b_first = (thread_m_blocks > 1), thread_block_reduce in its round-13 form, the round-7 B repack and the five B-addressing lines, thread_k = thread_n = 128, blocks = min(prob_n/thread_n, sms), the scale fetch and its layout, the patch-barrier lines, global_reduce / barrier_acquire / barrier_release (never entered by a timed shape), write_result, one cudaLaunchKernel per timed call, and no __launch_bounds__.

PITFALLS
- Do not add `.L2::256B` to cp_async4_pred (the A path): A is L2-resident and prefetching it would only evict B.
- Do not change the `n`(BYTES) immediate or the register constraints.
- 74,496 B must be passed to BOTH cudaFuncSetAttribute and the <<<...>>> launch for (4,8,8,8), through the existing smem_bytes<>() helper.
- Do not touch the m=33 path or any correctness-only shape.
- You cannot compile or profile. In your summary: paste the final cp_async4_stream text, state which form you used (cache_hint + prefetch, or the fallback), give the final smem size and stage count for every reachable instantiation, and confirm the round-14 reduction change is gone.