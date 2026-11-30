# Strategies in the fastest kernel of gemm_decode_m1

Fastest kernel: round 15, 0.5315 ms, 1.54x over round 0. Written by the finder after the last round.

## 1. 128-bit int4 vectorized B loads (catalog: Unvectorized loads)

- **Profiling signature:** Round 1 (the previous load path) compiled each 16 B B load into four 32-bit LDG.E.CONSTANT instructions: l1tex__t_sectors_pipe_lsu_mem_global_op_ld = 59.6 M vs the 14.68 M ideal (4.06x excess, derived__memory_l2_theoretical_sectors_global_excessive = 44.7 MB) and 4x the LSU instructions. With int4 loads the same counter is 14.79 M (0.8 % excess) in rounds 2-19, i.e. one 128-bit LDG per 16 B.
- **Fix:** Every B load is `v[u] = __ldcs(reinterpret_cast<const int4*>(base + (ASTEP*j+u)*N))` - one int4 (16 B = 8 halves) per thread per k row, reinterpreted as four __half2 for the math. The type is int4/uint4, never a struct of __half2 (which ptxas splits). A is read the same way with __ldg + int4.
- **Why it helps:** One 128-bit request per 16 B instead of four 32-bit requests removes 4x the L1/LSU transactions and 4x the sector traffic, so the load path stops being instruction- and sector-bound and the kernel becomes purely DRAM-bandwidth-bound.
- **First used in round 2:** 0.5435 ms, 1.44x over round 0

## 2. Warp-contiguous 512 B runs (NSLOT = 32) (catalog: Uncoalesced access)

- **Profiling signature:** Round 13 mapped 16 k groups into one warp: sectors stayed near ideal but dram__bytes_read.pct_of_peak_sustained_elapsed collapsed from 96.7 % to 30.27 % and the kernel took 1.703 ms instead of 533 us. Round 15 keeps NSLOT = 32 (static_assert(NSLOT == 32)), and measures 96.6 % of peak read / 533.2 us with ideal sectors.
- **Fix:** `const int s = tid % 32;` (column slot, columns n0 + s*8 .. +8) and `const int g = tid / 32;` (k group = warp id), so the 32 lanes of a warp are 32 consecutive column slots of the SAME k row: each load instruction is exactly one contiguous 512 B run of one k row, and each block owns BN = 256 contiguous columns.
- **Why it helps:** A warp instruction covering one 512 B contiguous run maps to a handful of DRAM pages instead of 32 scattered 16 B pieces across rows 57 KB apart, which is what keeps the DRAM bus at 96 % busy rather than 30 %.
- **First used in round 5:** 0.532 ms, 1.53x over round 0

## 3. Streaming evict-first loads (__ldcs) for read-once B (new, not in the catalog)

- **Profiling signature:** B is 448 MiB against a 100 MB L2, and the profiles show essentially zero reuse: lts__t_sector_hit_rate.pct = 0.56 % and l1tex__t_sector_hit_rate.pct = 0.31 % in rounds 10-19, with dram__bytes_read = 469.8 MB = K*N*2 exactly (B read once).
- **Fix:** All 8 B loads per chunk use `__ldcs` (evict-first, LDG.E.EF.128), so the streamed lines are marked for early eviction instead of normal caching; only the tiny 16 KB A row is read through the normal read-only path (__ldg).
- **Why it helps:** Since no byte of B is ever reused, normal caching would only churn L2 and evict the small A working set; the streaming hint keeps A resident in L1 and leaves the cache hierarchy free for the C traffic.
- **First used in round 3:** 0.5316 ms, 1.47x over round 0

## 4. In-block split-K fold: no DRAM partials (catalog: Global atomics and cross-block exchange)

- **Profiling signature:** Round 2 wrote 32 x 28672 FP32 split-K partials to DRAM and re-read them in a second kernel (dram__bytes_write 4.26 MB plus a second launch, 0.5435 ms). Round 11's atomic variant paid a cudaMemsetAsync plus RED.GLOBAL.ADD and was 0.5335 ms with a failed first submission. Round 15 writes only C: dram__bytes_write = 2.6 MB and a single launch.
- **Fix:** K is split inside the block over KGRP = 16 warps. Each warp's 8 FP32 accumulators go into the 16 KB shared buffer `sA` as a 16 x 256 FP32 partial table (two float4 stores per thread), one __syncthreads(), then 128 threads sum `red[q*BN + tid]` for q = 0..15 and write C once with __stcs. No atomics, no second kernel, no scratch allocation, no static state.
- **Why it helps:** The split-K intermediate never reaches DRAM, so the 3.7 MB write plus 3.7 MB read and the extra kernel launch disappear, and every C element is still produced deterministically by one thread.
- **First used in round 3:** 0.5316 ms, 1.47x over round 0

## 5. No-staging A broadcast from L1 (__ldg) (catalog: Exposed load latency (synchronous loads))

- **Profiling signature:** Before round 10 every block copied the whole 16 KB A row into shared memory and called __syncthreads() before consuming its first B load; smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio was 1.87 in round 7 and fell to 1.18 in round 10 while dram__bytes_read.pct_of_peak_sustained_elapsed rose 96.6 -> 96.71 %.
- **Fix:** The A staging loop and its barrier are gone. Each warp fetches only its own 16 B piece per chunk: `unpack8(av, __ldg(reinterpret_cast<const int4*>(A + ASTEP*j + UNROLL*g)))`, issued AFTER the B loads so the LDGs are already in flight. A is 16 KB (128 lines) and stays L1-resident.
- **Why it helps:** Removing the block-wide copy and barrier lets all warps start streaming B at cycle 0 and removes a rendezvous that made every block wait for its slowest warp; the broadcast load is an L1 hit that costs a few cycles instead of a 16 KB copy.
- **First used in round 10:** 0.5305 ms, 1.48x over round 0

## 6. One balanced wave: 112 equal blocks (new, not in the catalog)

- **Profiling signature:** With 224 blocks of 512 threads the grid was 1.58 blocks/SM and the profile showed sm__cycles_active.min = 797 k vs .max = 1446 k (0.55 ratio) - SMs finishing at very different times. Round 15 uses NB = 112 = N/BN blocks, exactly one per SM, and dram__cycles_active stays at 97.2 % of elapsed.
- **Fix:** `constexpr int BN = 256; constexpr int NB = N / BN;  // 112 blocks`, launched as `gemm_kernel<<<112, 512, 0, stream>>>` with __launch_bounds__(512): 112 blocks on 142 SMs, one block per SM, all blocks doing byte-identical work.
- **Why it helps:** Equal per-block work in a single wave means all blocks finish together, so there is no tail where a few SMs still stream while the rest of the GPU is idle - the DRAM bus stays busy until the end.
- **First used in round 5:** 0.532 ms, 1.53x over round 0

## 7. 8 independent loads in flight per thread (catalog: Exposed load latency (synchronous loads))

- **Profiling signature:** The kernel is latency-sensitive at low occupancy (sm__warps_active.avg.pct_of_peak_sustained_active ~33 %, one block/SM) and long_scoreboard dominates the stall reasons (145 per issued instruction in round 10, mio_throttle 0.02), i.e. warps wait on global loads.
- **Fix:** Each chunk issues all UNROLL = 8 B loads into `int4 v[8]` before any of them is consumed, then accumulates with `accum8(acc, av[u], v[u])` for u = 0..7; the A load is placed after the 8 LDGs so their latency overlaps it.
- **Why it helps:** Eight outstanding 16 B requests per thread (128 B in flight per thread, 128 KB per SM) give the memory pipeline enough independent work that a warp never stalls on a single load's latency, keeping the DRAM queue full at low occupancy.
- **First used in round 1:** 0.5418 ms, 1.45x over round 0

## 8. Fully unrolled k loop (straight-line 512 loads) (new, not in the catalog)

- **Profiling signature:** Rounds 6-10 ran a rolled loop of 32 iterations with a counter, a back edge and a per-iteration pointer increment (IADD3/ISETP/BRA in the SASS of the loop body). Round 15 measures 0.5315 ms vs 0.5305 ms for the rolled version - the change is neutral in time, so this is a code-shape fact, not a measured win.
- **Fix:** `#pragma unroll` on the outer loop expands all NCHUNK = 64 chunks, so the whole k loop is one basic block of 512 loads with no counter and no branch, and every address is a compile-time offset from the single base pointer `base`.
- **Why it helps:** With no back edge, ptxas can schedule and hoist loads across former chunk boundaries and the loop costs zero control instructions; the effect is neutral here because the kernel is already DRAM-bound.
- **First used in round 15:** 0.5315 ms, 1.54x over round 0

## 9. Bank-conflict-free shared use (catalog: Bank conflicts)

- **Profiling signature:** Round 0 fired ncu's SharedMemoryConflicts and UncoalescedSharedAccess rules: 58.7 M bank conflicts, 20-way average, 79.9 % of shared-load wavefronts (l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld = 73.5 M). Round 15's only shared traffic is the epilogue partial table, read at stride 256 floats, and its k loop touches no shared memory at all.
- **Fix:** There is no shared B tile: the warp reads B into registers only. The single shared buffer `sA[K]` is used solely as a 16 x 256 FP32 partial table, written with two float4 stores per thread at `red + g*BN + s*VEC` and read as `red[q*BN + tid]` with stride 256 floats.
- **Why it helps:** Eliminating the shared B tile removes the 20-way conflicts entirely, and the stride-256 read maps each of the 32 lanes of a warp to a different bank, so the epilogue reduction runs conflict-free.
- **First used in round 1:** 0.5418 ms, 1.45x over round 0

## 10. Streaming C stores (__stcs) (new, not in the catalog)

- **Profiling signature:** C is 112 KB written once and never re-read by this kernel (dram__bytes_write = 2.6 MB including the partial-free epilogue), while 448 MB of B streams through the same L2 (lts__t_sector_hit_rate.pct = 0.56 %).
- **Fix:** The single C store per output column is `__stcs(&C[n0 + tid], sum);` - a write-streaming / evict-first store instead of a normal store.
- **Why it helps:** A streaming store does not allocate a normal L2 line for data that will never be re-read, so the C writes do not displace the streaming B traffic or the small A working set.
- **First used in round 10:** 0.5305 ms, 1.48x over round 0
