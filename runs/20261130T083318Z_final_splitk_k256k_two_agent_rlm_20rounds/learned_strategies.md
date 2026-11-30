# Strategies in the fastest kernel of gemm_splitk_k256k

Fastest kernel: round 7, 2.961 ms, 13.13x over round 0. Written by the finder after the last round.

## 1. Two-stage cp.async pipeline, load before compute (catalog: Exposed load latency (synchronous loads))

- **Profiling signature:** Round 0 (38.83 ms): smsp__inst_executed_op_ldgsts.sum = 0, stall:long_scoreboard 13.79 warps per issued instruction, tensor pipe 3.58 % of peak, DRAM 3 %; the global->shared copies were synchronous stores followed by __syncthreads.
- **Fix:** Every k-tile is copied with cp.async.cg (16 B per thread) into a double-buffered shared tile; per iteration the kernel does cp_wait<0>(), one __syncthreads(), issues the next tile's copies, cp_commit(), and only then computes, so the copies of tile kt+1 overlap the whole compute of tile kt.
- **Why it helps:** The copy latency is hidden behind the MMA of the previous tile instead of stalling the warp on a scoreboard; the barrier also doubles as the proof that the stage being refilled is free, so only one barrier per k-tile is needed.
- **First used in round 1:** 6.645 ms, 5.85x over round 0

## 2. 128x256 tile with split-K=4 (catalog: Missing reuse)

- **Profiling signature:** Round 2 (6.646 ms): 12.9 GB of L2 reads for a 1.07 GB unique footprint (lts__t_sectors_srcunit_tex_op_read 604 M sectors), lts__throughput 60 % of peak, DRAM only 41.9 %, L2 hit 88.6 % — the kernel was L2-traffic bound, at 16 B of L2 traffic per MAC.
- **Fix:** Block tile 128x256x64 (grid 4x8) so each A tile is reused by 4 column blocks and each B tile by 8 row blocks, with the k-range split 4 ways (kbase = blockIdx.z*65536) so 128 blocks still fill 142 SMs in one wave; L2 traffic falls to 12 B/MAC and total L2 reads to 6.0 GB.
- **Why it helps:** A larger tile raises the arithmetic intensity per byte fetched from L2/DRAM, and split-K keeps every SM busy so the extra tile size is not paid for with idle SMs or a larger reuse window.
- **First used in round 3:** 5.19 ms, 7.49x over round 0

## 3. Chunk-major unpadded A with ldm=16 (catalog: Bank conflicts)

- **Profiling signature:** With a padded A tile the 128x256x64 tile needed more than the 101376 B shared-memory limit (A padded at BK+8 would be 9216 halves per stage), which forced the smaller BK=32 tile (round 5: 5.828 ms, tensor pipe 68.3 %, 19.6 MB of spill traffic); padded A also cost 20-way bank conflicts in round 0 (1.07e9 conflicts).
- **Fix:** A is stored in shared memory chunk-major, unpadded: element (row, col) of the k-tile lives at ((col>>4)*BM + row)*16 + (col&15), so a 16-column k-slice is 128 contiguous rows of 16 halves and an A fragment is a single ldmatrix with ldm = 16 (A_STAGE = 8192 halves instead of 9216).
- **Why it helps:** Dropping A's padding saves 2 KB per stage, which is exactly what lets BK=64 and the 128x256 tile fit in 100352 B, halving the barrier count; the 16-half stride gives conflict-free ldmatrix reads (8 rows x 32 B covering all 32 banks).
- **First used in round 6:** 4.414 ms, 8.80x over round 0

## 4. BK=64 with two stages (one barrier per 64-wide tile) (catalog: Producer-consumer conflicts)

- **Profiling signature:** Round 4 (5.111 ms): stall:barrier 3.32 and stall:wait 2.64 per issued instruction, i.e. 13.6 % + 10.8 % of warp cycles, with 2048 block-wide __syncthreads per block at BK=32 and tensor pipe 70.1 %.
- **Fix:** BK = 64 with STAGES = 2: 1024 k-tiles per block instead of 2048, four kk steps of 16 per tile, one cp_wait + one __syncthreads + one commit per tile, and the refill issued before the compute so the second stage needs no third buffer.
- **Why it helps:** Halving the number of block-wide barriers and doubling the MMA work between them removes the barrier/wait overhead that was keeping the tensor pipe idle a third of the time, without spending shared memory on a third stage.
- **First used in round 6:** 4.414 ms, 8.80x over round 0

## 5. 32x64 warp tiles (four accumulator groups per warp) (new, not in the catalog)

- **Profiling signature:** Round 2 (6.646 ms): 4 ldmatrix per 4 HMMA per kk step (1.0 ldmatrix/HMMA), 0.0625 B of shared reads per MAC, shared wavefronts 201 M against an LSU at 24 % of peak, and only 2 warps per scheduler.
- **Fix:** Each of the 16 warps owns a 32x64 output tile: 2 A fragments (rows wm*32+0/16) and 4 B fragments (columns wn*64+j*16), 8 HMMA per kk step fed by 6 ldmatrix, 64 accumulator registers per thread.
- **Why it helps:** Widening the warp tile amortises each ldmatrix over twice as many MMA (0.75 instead of 1.0 per HMMA) and cuts shared-read bytes per MAC to 0.047, so the shared pipe stops competing with the tensor pipe.
- **First used in round 3:** 5.19 ms, 7.49x over round 0

## 6. Single-buffered fragments with bf recycling (no prefetch) (new, not in the catalog)

- **Profiling signature:** Round 6 (4.414 ms): 128 registers per thread with 12.61 MB of local-memory traffic (L2 Theoretical Sectors Local 29.4 M on the mma line, 12.6 M on ld_a), stall:long_scoreboard 8.31 per issued instruction, tensor pipe 61 %.
- **Fix:** Drop the A double buffer and the cross-k prefetch: a[2] is loaded at the top of each kk step, bf[4] is refilled immediately after its last use inside the j loop, giving 96 fragment registers (16 + 16 + 64) and no spilled address state.
- **Why it helps:** Freed registers let ptxas keep the hoisted copy and fragment addresses in registers instead of local memory, removing the reload stalls; recycling bf right after its last use still spreads the next step's B loads across the current step's 8 MMA.
- **First used in round 7:** 2.961 ms, 13.13x over round 0

## 7. Padded B rows (LDB = 264) (catalog: Bank conflicts)

- **Profiling signature:** Round 0 (38.83 ms): l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum = 1.07e9 (20-way on average) and the ncu rule "Shared Memory Conflicts" estimated 11 % speedup; shared wavefronts were 1.61e9 against 0.54e9 ideal.
- **Fix:** The B tile keeps an 8-half pad per row (LDB = BN + 8 = 264 halves = 528 B), so the row stride is 4 mod 32 words; A gets its conflict-free layout from the chunk-major form instead of padding.
- **Why it helps:** A row stride that is coprime-ish with the 32 banks makes a column-wise ldmatrix touch 32 different banks, so one wavefront serves the whole warp instead of 20.
- **First used in round 1:** 6.645 ms, 5.85x over round 0

## 8. Split-K reduction through the dead pipeline buffer (catalog: Global atomics and cross-block exchange)

- **Profiling signature:** Round 1 (6.645 ms) had no split-K and only 64 tiles for 142 SMs (ncu: grid too small, 0.9 waves, SMs idle); a naive split-K would have needed partials in DRAM plus a second kernel (arithmetic intensity < 1 FLOP/B for the reduction pass).
- **Fix:** After the last k-tile the pipeline buffer is reused as a float[128][128] staging tile; each warp stores its accumulator fragments with ldm=128 and the block reduces its two 128-column halves with coalesced global atomicAdd into C, while launch_gemm issues cudaMemsetAsync(C,0,M*N*4,stream) in the same stream on every call.
- **Why it helps:** The 4 split-K contributions are combined inside the kernel with 100 KB of shared memory as the staging area, so no partial sums and no second kernel ever touch DRAM, and the atomics are fully coalesced (one per element per block).
- **First used in round 2:** 6.646 ms, 5.84x over round 0

## 9. Hoisted copy state with compile-time stage immediates (new, not in the catalog)

- **Profiling signature:** Round 3 (5.19 ms): 29.3 M instructions on __cvta_generic_to_shared, 21.0 M on the stage pointer helper, 25.2 M on the per-tile copy bookkeeping and 12.6 M each on the cur/nxt rotations — 37 % of all issued instructions were address arithmetic.
- **Fix:** Each thread computes once, before the loop, one shared byte address per operand (sbase plus a constant index) and one global pointer per operand (A + (bm+ar)*K + kbase + ac, B + (kbase+rb)*N + bn + qb); cp16o<OFF> folds the stage and unit offsets into the cp.async address immediate, and the pointers advance by BK / BK*N per tile inside load_tile.
- **Why it helps:** The copy loop becomes six cp.async instructions with immediate offsets and two 64-bit adds, so the LSU issue path is not clogged with address math and the copies are issued early enough to overlap the compute.
- **First used in round 4:** 5.111 ms, 7.61x over round 0

## 10. 512 threads, 4x4 warp grid (16 warps/SM) (new, not in the catalog)

- **Profiling signature:** Round 1 (6.645 ms): 8 warps per SM = 2 per scheduler, stall:math_pipe_throttle 4.2 and stall:barrier 2.4 per issued instruction, achieved occupancy 16.7 %, tensor pipe 47.9 %.
- **Fix:** Block size 512 threads arranged as a 4x4 warp grid over the 128x256 tile (warp tile 32x64), one block per SM with 100352 B of dynamic shared memory and __launch_bounds__(512).
- **Why it helps:** Doubling the warps per scheduler gives each scheduler a second independent MMA stream to issue from, so pipe latency and barrier waits in one warp are covered by another while the shared-memory budget stays a single block per SM.
- **First used in round 2:** 6.646 ms, 5.84x over round 0
