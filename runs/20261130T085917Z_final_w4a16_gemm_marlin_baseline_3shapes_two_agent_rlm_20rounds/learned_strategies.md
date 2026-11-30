# Strategies in the fastest kernel of memory_w4a16_gemm_marlin

Fastest kernel: round 16, 0.04211 ms, 1.06x over round 0. Written by the finder after the last round.

## 1. Uniform single-strip grid: no cross-block exchange (catalog: Global atomics and cross-block exchange)

- **Profiling signature:** Round-0 profile at m1 (86 vs 142 blocks): with blocks = sms = 142 and n_tiles = 86, iters = 20 < k_tiles = 32, so every block ran 2-3 column slices with slice_count = 4 and executed the barrier_acquire/global_reduce/barrier_release chain (120 red.relaxed.gpu ops, 11 membar stall samples, a spin loop on a lock load), plus 4 of 142 blocks got zero work (sm__cycles_active.min = 1922 vs 70081 avg, 97.3% below). Stripe simulation showed 137 blocks at 20 tiles, 1 at 12, 4 at 0.
- **Fix:** marlin_cuda sizes the grid by column strips instead of SMs: n_strips = prob_n / thread_n; blocks = min(n_strips, sms). For n=11008, thread_n=128 this is 86 blocks, so iters = ceildiv(k_tiles*n_tiles, blocks) = k_tiles and every block gets slice_row = 0, slice_col_par = blockIdx.x, slice_count = 1, slice_idx = 0. global_reduce, barrier_acquire and barrier_release are never entered; write_result alone emits the strip.
- **Why it helps:** Removes the serialized cross-block reduction (lock, fence, spin, and an extra FP16 round-trip of the C tile through L2) and gives every block an identical 32-k-tile workload, so no SM idles and the DRAM stream is never interrupted by a barrier chain.
- **First used in round 6:** 0.04301 ms, 1.04x over round 0

## 2. Per-block-contiguous weight repack (sequential streams) (new, not in the catalog)

- **Profiling signature:** Round-0/round-1 profile at m1: 23.29 MB of DRAM reads at 781.7 GB/s = 85.9% of the 910 GB/s peak, of which 22.54 MB (96.8%) is the packed 4-bit weight stream B; every block read it as 256 chunks of 1024 B at an 88,064-byte stride. Round-16 profile after the repack: 804 GB/s = 88.37% of peak, L2 throughput 24%.
- **Fix:** prepare_w4a16_weights adds a final permutation of the Marlin-packed array: with rg = k/16 and nblk = n/128, chunk (r, j) is copied to int4 offset j*(rg*64) + (r/8)*512 + (r%8)*64, so strip j (128 columns) becomes one contiguous k*64-byte run holding its 128-k tiles and, inside each tile, its 8 row-groups in order. Buffer size is unchanged. In the kernel b_gl_rd_delta_o = b_sh_stride*thread_k_blocks, b_gl_rd_delta_i = threads, the block base is slice_col*(b_sh_stride*thread_k_blocks*k_tiles), and B_ptr is recomputed per slice instead of bumped.
- **Why it helps:** Each block now streams its whole 256 KB slice of B sequentially in 8 KB bursts instead of jumping 88 KB between 1 KB chunks, which restores DRAM page/burst locality for the stream that is 96.8% of all traffic; the bytes themselves are unchanged and irreducible.
- **First used in round 7:** 0.04221 ms, 1.05x over round 0

## 3. Deeper k tile: thread_k = 128 for m > 16 (catalog: Producer-consumer conflicts)

- **Profiling signature:** Round-0/round-1 profile at m1: barrier is the top warp stall (9559 of 25800 samples; smsp__average_warps_issue_stalled_barrier_per_issue_active = 4.71). With the old (4,16,4) tile for m > 16, thread_k_blocks = 4 makes group_blocks/thread_k_blocks = 2 > 1, so the round-0 patch `if (group_blocks != -1 && group_blocks / thread_k_blocks > 1) __syncthreads();` fired inside the main loop and the block executed TWO block-wide barriers per 64-wide k tile (40 per block over 20 tiles).
- **Fix:** marlin_cuda selects thread_k = 128 for prob_m > 16 (thread_k_blocks = 8). Then group_blocks/thread_k_blocks = 1, so the group-split patch barrier compiles out and the block executes exactly one __syncthreads() per 128-wide k tile. The instantiation list gains (2/3/4, 8, 8, 8) entries.
- **Why it helps:** Halves the number of block-wide barriers per unit of k work and doubles the k span each barrier protects, so warps spend less time waiting at the barrier and the cp.async groups are issued without being held back.
- **First used in round 3:** 0.04301 ms, 1.00x over round 0

## 4. Narrow n tile for m > 16 (thread_n 256 -> 128) (catalog: Producer-consumer conflicts)

- **Profiling signature:** Round-1 profile/table: m64 (config (4,16,4,8)) was 0.0512 ms while m1 and m16 were 0.0429/0.0430 ms, although all three read the same 23.3 MB; with thread_n = 256 there were only 43 n_tiles for 142 blocks, so the stripe math gave slice_count = 4 (a 4-deep serialized reduce) and thread_block_reduce ran a 4-way tree (red_off = 2, 12 barriers) with a 4-warp k-split.
- **Fix:** marlin_cuda uses thread_k = 128 AND thread_n = 128 for prob_m > 16. thread_n_blocks = 8 gives k_groups = 2, red_off = 1 (a 2-way tree, 3 barriers), n_tiles = 86 so blocks = min(86, sms) = 86 and slice_count = 1, and per-stage shared memory drops to 24,832 B so four stages still fit in 99,328 B.
- **Why it helps:** Halving the k-split halves both the shared-memory reduce tree and the cross-block slice chain, and the smaller tile keeps the 4-stage prefetch depth inside the 101 KB per-block budget instead of forcing 3 stages.
- **First used in round 5:** 0.04301 ms, 1.01x over round 0

## 5. Per-instantiation cp.async issue order (B first for m>16) (catalog: Producer-consumer conflicts)

- **Profiling signature:** Measured A/B on identical code except statement order: with A issued first m1 = 0.04221 and m64 = 0.04710 ms; with B issued first m1 = 0.04275 and m64 = 0.04627 ms. The m>16 tile issues 4 A cp.async per thread (16 KB per tile, an L2-resident 512 KB slab shared by all 86 blocks) and only 2 B cp.async (8 KB per tile, a cold DRAM read and 89% of the traffic), so order moved the m64 result by 1.8% in opposite directions on the two instantiations.
- **Fix:** fetch_to_shared is factored into copy_b / copy_s / copy_a lambdas and ordered by a compile-time flag `constexpr bool b_first = (thread_m_blocks > 1);`: B, scales, A for the m > 16 instantiations and A, B, scales for the m <= 16 ones. All three stay in the same cp.async commit group before the single cp_async_fence().
- **Why it helps:** Putting the DRAM-bound copies ahead of the L2-resident ones stops the cold weight requests from queueing behind A's L2 hits in the LSU/L1 path on every tile; the m <= 16 tile has a different A/B instruction mix and keeps the opposite order.
- **First used in round 10:** 0.0429 ms, 1.04x over round 0

## 6. Scale fragment loaded once per pipe, not per sub-tile (new, not in the catalog)

- **Profiling signature:** Round-13/16 comparison at the same everything else: m1 0.04258 -> 0.04211, m16 0.04301 -> 0.04301, m64 0.04622 -> 0.04608 ms. In the round-16 profile the remaining long_scoreboard samples sit on the dequant/scale HMUL2 chain (887 of 1217 samples on that source line, 812 long_scoreboard) and 75 samples of barrier stall sat on the B-fragment shared load, i.e. the shared-memory traffic feeding the dequant path is on the critical path.
- **Fix:** fetch_to_registers loads the 16-byte scale fragment only once per pipeline slot (`if (group_blocks != -1 && k % 2 == 1)` into `FragS frag_s_cur[4]`) instead of once per k sub-tile into `frag_s[k % 2]`, and matmul scales both sub-tiles from `frag_s_cur[j]`. Valid because g = group_blocks/thread_k_blocks = 1 for every reachable instantiation, so both sub-tiles of a 128-k tile share one scale group.
- **Why it helps:** Removes half of the per-tile shared-memory reads (and their address arithmetic) from the loop that feeds the tensor cores, shortening the dependency chain that the dequant/scale path waits on.
- **First used in round 16:** 0.04211 ms, 1.06x over round 0

## 7. Per-instantiation stage count and exact shared-memory size (new, not in the catalog)

- **Profiling signature:** Round-12/13 comparison, one variable (m<=16 dynamic shared memory 100,352 B -> 37,632 B): m1 0.04291 -> 0.04258 ms. Round-15 measured the opposite direction on the big tile: (4,8,8,8) 4 -> 3 stages cost m64 0.04622 -> 0.04915 ms. Round-16 launch stats: 130 registers/thread, 1 block/SM, 0 spill requests.
- **Fix:** A constexpr smem_bytes<TM,TN,TK,ST>() computes stages*(A + B + S)*16 per instantiation and feeds BOTH cudaFuncSetAttribute and the <<<>>> launch argument. Stage counts are per instantiation: 3 for (1,8,8,-1)/(1,8,8,8) = 37,632 B (under the 48 KB default, so no opt-in carveout), 4 for (2/3/4,8,8,8) = 66,560 / 82,944 / 99,328 B.
- **Why it helps:** Keeps each instantiation at the deepest pipeline its shared-memory budget allows while never over-requesting: the small tile avoids the opt-in carveout and its per-launch reconfiguration, and the big tile keeps 2 B groups in flight instead of 1.
- **First used in round 13:** 0.04258 ms, 1.05x over round 0

## 8. Kernel attributes set once, outside the timed launch (new, not in the catalog)

- **Profiling signature:** Round-0 vs round-1: cudaFuncSetAttribute(MaxDynamicSharedMemorySize, 96 KB) ran on every call before the launch, inside the timed region; hoisting it moved m16 from 0.04413 to 0.04301 ms (1.1 us) with no kernel change. Total measured per-call cost outside the kernel was ~13 us on every shape (m1 kernel 28.96-29.89 us vs 42.0-43.0 us reported).
- **Fix:** set_smem_attr<TM,TN,TK,ST,GB>(bytes) wraps cudaFuncSetAttribute in a function-local `static bool done`, so the attribute is set once per instantiation and the timed path performs exactly one cudaLaunchKernel and no attribute call.
- **Why it helps:** The launch configuration is a compile-time property; setting it once keeps the per-call CPU/launch cost off the critical path, which matters because the measured per-call overhead is ~30% of the reported time at these shapes.
- **First used in round 1:** 0.04294 ms, 1.01x over round 0
