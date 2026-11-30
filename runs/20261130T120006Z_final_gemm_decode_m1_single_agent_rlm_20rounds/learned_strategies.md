# Strategies in the fastest kernel of gemm_decode_m1

Fastest kernel: round 17, 0.5294 ms, 1.47x over round 0. Written by the single agent after the last round.

## 1. Decode-shaped GEMV streaming (no B tiling) (new, not in the catalog)

- **Profiling signature:** Round 0 (WMMA tiling) took 0.7745 ms; its structure re-reads B through shared tiles and syncs per 16-deep k-step. After the rewrite, round-6 profile (same mapping as round 17): Compute (SM) Throughput 2.57% of peak, Executed IPC 0.11, Issue Slots Busy 2.54%, while gpu__dram_throughput 97.3% of peak with dram__bytes_read = 469.8 MB, i.e. exactly the B footprint read once. ncu rule HighPipeUtilization fired with a 97.97% estimate: the work is pure streaming, not arithmetic.
- **Fix:** The kernel is a specialized M=1 GEMV: grid = 28672/BN = 224 blocks, each block owns one 256-column tile of B and walks all K=8192 rows. There is no shared-memory tile of B and no __syncthreads inside the k-loop (only one barrier in the epilogue). Each thread keeps 8 FP32 accumulators and streams its own 16-B slice of every row it touches.
- **Why it helps:** With M=1 the arithmetic intensity is ~1 FLOP/byte, so the kernel can only be as fast as B can be read from DRAM. Removing the tiled producer/consumer structure (shared staging + two barriers per k-step) removes all barrier and shared-memory work from the hot loop and lets every warp issue global loads continuously.
- **First used in round 1:** 0.5407 ms, 1.44x over round 0

## 2. 16-B uint4 coalesced loads of B (catalog: Unvectorized loads)

- **Profiling signature:** Round 0 staged B with scalar __half element copies (2 B per thread per instruction, 128 B per warp request). Round-6 profile: l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum = 14,794,752 sectors for 469.8 MB read, i.e. 32 B per sector = 100% sector utilization, and 14,750,733 L2 sectors with no excessive sectors in the ncu rules (the 'Uncoalesced Global Accesses' rule never fired after the rewrite).
- **Fix:** B is cast to const uint4* and every access is a 16-B vector load: COLS = BN/8 = 32 threads cover one 256-column row segment (a full 512-B contiguous run per warp), thread t reads chunk (bn/8 + t) of its row.
- **Why it helps:** One 16-B load per thread per row turns a warp's request into exactly four 128-B transactions covering a contiguous 512-B run, so no sector is fetched twice and the LSU issues 8x fewer instructions per byte than scalar half loads.
- **First used in round 1:** 0.5407 ms, 1.44x over round 0

## 3. 8 in-flight 16-B loads per thread (catalog: Exposed load latency (synchronous loads))

- **Profiling signature:** Round-1 profile: Warp Cycles Per Issued Instruction 242.3, 'No Eligible' 97.52% of cycles, Eligible Warps Per Scheduler 0.03, stall long_scoreboard 132.1 cycles and mio_throttle 74.9 cycles per issued instruction, with DRAM at 95.3% and SM at 2.57% - latency-bound on the load stream. Round 6 (8-deep, 512 threads) reached 97.34% DRAM active.
- **Fix:** Each thread owns 8 *consecutive* k-rows (UNROLL=8, KSTEP = KLANES*UNROLL = 128 rows per block iteration). The 8 uint4 loads are issued back to back into a uint4 v[8] register array before any of them is consumed, then the FMAs consume them; a #pragma unroll 1 keeps the outer k-loop rolled so the burst pattern is preserved.
- **Why it helps:** Eight independent loads per thread per iteration give the memory system ~8x the outstanding requests, so DRAM latency is covered by request-level parallelism instead of by waiting: the warp stalls once per 8 loads rather than once per load.
- **First used in round 1:** 0.5407 ms, 1.44x over round 0

## 4. No shared staging for A, per-thread read-only A (new, not in the catalog)

- **Profiling signature:** Round-1 profile: l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum 14,909,440 vs dram__sectors_read.sum 14,682,960 (only ~1.5% excess), showing A re-reads stay in L1/L2; the barrier that guarded the As tile is gone, and shared-memory traffic in the hot loop is zero (round-6 static shared memory = only the epilogue scratch). Round-3 profile after removing it: 536.7 us vs 545.1 us at the same DRAM volume.
- **Fix:** The 16-KiB As[K] shared array and both __syncthreads() calls of the k-loop were deleted. Each thread fetches its own 16-B chunk of A with __ldg (AN = UNROLL/8 = 1 uint4 per k-step, 8 half values = the 8 rows it owns), unpacked with __half22float2.
- **Why it helps:** The 32 threads of a warp share only 8 distinct A chunks, so their __ldg requests collapse onto the same sectors and A (16 KiB) stays resident in L1 - the broadcast that shared memory used to provide comes for free, and the block-wide barriers that serialized load and compute are removed.
- **First used in round 3:** 0.5343 ms, 1.45x over round 0

## 5. Evict-first streaming hint on B, read-only on A (new, not in the catalog)

- **Profiling signature:** L2 is 96-100 MB while B is 448 MiB, so nothing can be reused: round-6 profile lts__t_sector_hit_rate.pct 0.57% and l1tex__t_sector_hit_rate.pct 1.05% with DRAM at 97% - the traffic is a pure stream, and normal-priority fills would evict the 16-KiB A working set and useful L2 lines.
- **Fix:** The 8 B loads per iteration use __ldcs (ld.global.cs, evict-first / streaming) while A uses __ldg (read-only path); the C store is a plain global store.
- **Why it helps:** Marking B evict-first keeps the streamed 448 MiB from displacing the small hot A lines in L1/L2 and frees cache ways for in-flight lines, so the read path runs at DRAM speed without cache thrash.
- **First used in round 3:** 0.5343 ms, 1.45x over round 0

## 6. Padded shared epilogue reduction (catalog: Bank conflicts)

- **Profiling signature:** Round-1 profile: l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum = 28,730 over 43,008 shared stores; ncu rules SharedMemoryConflicts (estimated 2.03x on the epilogue) and UncoalescedSharedAccess (28,672 excessive wavefronts of 1,060,864). Round-6, with the padded scratch, reports no bank-conflict rule.
- **Fix:** The partial sums are written as red[ty][tx*8+j] into a padded scratch float red[KLANES][BN+1] (BN+1 = 257 words), then only the first BN threads each read one column red[t][tid] over t = 0..KLANES-1 and write C[bn+tid] once.
- **Why it helps:** Row-wise writes are contiguous and the +1 pad shifts every row by one bank, so the column reads of the reduction hit 32 distinct banks instead of 16-way conflicts; C is written by one coalesced 1-KiB store.
- **First used in round 7:** 0.5304 ms, 1.47x over round 0

## 7. Two-blocks-per-SM grid (BN=256, 512 threads) (new, not in the catalog)

- **Profiling signature:** Round-3 profile with the 448-block x 256-thread grid: launch__waves_per_multiprocessor 0.53, Achieved Occupancy 52.09% (25 of 48 warps), and the WorkloadImbalance rule fired (min SMSP 13.31% below average, estimated 5.28%). Round-6 profile with 224 blocks x 512 threads: Achieved Occupancy 33.22% of a full device but 97.34% DRAM active, and it was the fastest of all tile/block sweeps (BN 64/128/256/512, 256/512/1024 threads).
- **Fix:** Launch configuration: BN = 256 columns per block with THREADS = 512, so COLS = 32 threads per row segment and KLANES = 16 independent k-lanes per block; the grid is 224 blocks, so two blocks land on each of the 112 SMs used and each thread keeps exactly 8 loads in flight.
- **Why it helps:** The 224-block grid puts two independent blocks (32 warps) on each active SM instead of one, doubling the independent load streams per SM while keeping each warp's request a full 512-B contiguous run; the 256-column tile is the largest that still fits this occupancy without losing row locality.
- **First used in round 6:** 0.5294 ms, 1.47x over round 0

## 8. Running-pointer addressing (new, not in the catalog)

- **Profiling signature:** Round-1 profile: 19,509,504 executed instructions for 917,504 warp-level 16-B loads, Issue Slots Busy 2.54% - the loop's index math (64-bit multiply-add per load) was pure overhead on a 2.57%-busy SM, and register pressure was 44 regs/thread.
- **Fix:** Both base addresses are formed once before the loop (bp = B + (ty*UNROLL)*KV + bn/8 + tx, ap = A + ty*AN) and advanced by constants per iteration (bp += KSTEP*KV, ap += KLANES*AN), so each of the 8 loads uses only an immediate offset u*KV from one 64-bit pointer.
- **Why it helps:** One 64-bit add per iteration replaces eight 64-bit multiply-adds, shrinking the instruction stream and the register footprint of the address arithmetic so the load burst stays back to back.
- **First used in round 13:** 0.5315 ms, 1.47x over round 0
