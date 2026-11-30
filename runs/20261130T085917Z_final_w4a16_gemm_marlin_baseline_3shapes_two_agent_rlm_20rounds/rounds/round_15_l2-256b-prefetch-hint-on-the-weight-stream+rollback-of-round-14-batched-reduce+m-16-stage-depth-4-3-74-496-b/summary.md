Round 13 kernel verbatim + 2 changes (kernel.cuh only).
1) cp_async4_stream (B + scales; cp_async4_pred/A path untouched) now uses the cache_hint AND prefetch form (assembler accepted, no fallback needed):
  asm volatile(
    "{\n"
    "   .reg .b64 p;\n"
    "   createpolicy.fractional.L2::evict_first.b64 p, 1.0;"
    "   cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], %2, p;\n"
    "}\n" :: "r"(smem), "l"(glob_ptr), "n"(BYTES)
  );
cp-size stays 16, .cg kept, evict_first kept, constraints/immediate unchanged.
2) (4,8,8,8) only: new STAGES_K128_M4 = 3 -> SMEM_K128_M4 = smem_bytes<4,8,8,3>() = 74496 B, passed to both cudaFuncSetAttribute and the <<<>>> launch via the existing helpers. I expect this to LOSE a little (round 3 lost 2% going 4->3 stages; only one 8 KB B group in flight), implemented as asked for the number.
Reachable instantiations (threads 256, thread_k = thread_n = 128): (1,8,8,-1) and (1,8,8,8) 3 stages / 37632 B; (2,8,8,8) 4 / 66560; (3,8,8,8) 4 / 82944; (4,8,8,8) 3 / 74496; unreachable (1..4,16,4,*) 4 / 98304 (SHARED_MEM).
Round-14 reduction change is gone: thread_block_reduce is round 13's per-m_block loop. Untouched: name, interfaces, b_first lambda order, repack + 5 B-addressing lines, scales, patch barrier, grid rule, no __launch_bounds__, one launch.
