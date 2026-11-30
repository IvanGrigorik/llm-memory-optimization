# Strategies in the fastest kernel of memory_w4a16_gemm_m64

Fastest kernel: round 27, 0.0512 ms, 105.90x over round 0. Written by the single agent after the last round.

## 1. Exact integer weights with per-128-k FP32 scale fold (new, not in the catalog)

- **Profiling signature:** Round 9 (scaled-weight scheme): HMMA 3.17M and LDSM 2.11M per launch, math_pipe_throttle 5.78 (top stall), sm__pipe_tensor_cycles_active 40.3% of peak - two MMA passes over FP16 hi/lo weight halves were needed to stay exact. Round 27: HMMA 1.42M, LDSM 1.42M, tensor pipe 46.4%, math_pipe_throttle 2.9, duration 95.8 -> 33.4 us. dram__bytes_read stays 23.79 MB, i.e. exactly the packed n*k/2 footprint.
- **Fix:** Weights are staged into shared memory as the exact small integers (q-8) in FP16, so ONE mma per k16 step suffices. A second accumulator (accg) collects those products for a whole 128-k group; every group FOLD multiplies it by the exact FP16->FP32 group scale and adds it into the total: y[r][c] = sum_g s[c][g]*sum_{k in g} x[r][k]*(q[c][k]-8). The per-lane scale pairs for the lane's four accumulator columns (col0+2t, +1 and col0+8+2t, +1) are read once per group from packed_s and advanced by n.
- **Why it helps:** Removing the scale from the weight operand halves the tensor-core work, the ldmatrix traffic and the weight staging (one shared array instead of two hi/lo arrays), while every product stays exact in FP32 so there is only one rounding per 128-k group - more accurate than the hi/lo scheme it replaced.
- **First used in round 14:** 0.07024 ms, 76.96x over round 0

## 2. 80-column tile, one block per SM (catalog: Missing reuse)

- **Profiling signature:** Round 15 (32-column tile, 344 blocks): launch__grid_dim_x 344, launch__waves_per_multiprocessor 0.81, lts__t_sectors.sum 5.52M, SM active 65% of elapsed, duration 58.7 us. Round 27: grid 138, waves 0.97, lts__t_sectors 3.04M, duration 33.4 us; dram__bytes_read unchanged at 23.8 MB, so the saving is L2/L1 traffic, not DRAM.
- **Fix:** CBLK = 80, so n = 11008 gives exactly 138 blocks: one block on each of 138 SMs, no second wave. Each block stages the 64x128 x tile once per group and reuses it across all 80 columns (five 16-column warp bands), so the x tile is re-read from L2 138 times instead of 344.
- **Why it helps:** A single balanced wave removes the ~19% tail where some SMs ran two blocks and others one, and fewer blocks means proportionally fewer redundant fetches of the shared x tile through L2.
- **First used in round 18:** 0.05222 ms, 104.82x over round 0

## 3. Whole 128-k group per iteration, branch-free (new, not in the catalog)

- **Profiling signature:** Round 14 (64-wide k tile): 5.89M IMAD, 1.95M IADD3, 1.97M SHF, 1.61M LOP3 and 0.53M SEL against only 1.59M HMMA, i.e. over half of all issued instructions were per-tile loop overhead, with two barriers per 64-k tile. Round 15 with KT=128: smsp__inst_executed.sum 22.3M -> 11.9M for the same math, issue_active 40% -> 22% for a shorter kernel.
- **Fix:** KT = 128 so one loop iteration stages and consumes a whole 128-k group: shared-memory strides become LDX = 136, all staging addresses (dx0/dx1, dw0/dw1, xp, wp0/wp1) are hoisted out of the loop and advanced by constants (KT, wstep = 16*n), every bounds check is replaced by index clamping (dcol, xrc), and the last tile is peeled so the loop body has no branch and no bounds select.
- **Why it helps:** Staging, address arithmetic and the two __syncthreads() are paid once per 128 k instead of once per 64 k, and the clamped/peeled form removes the predication and IMAD/IADD3 stream that dominated the SASS.
- **First used in round 15:** 0.06656 ms, 82.13x over round 0

## 4. Register prefetch of the next group's operands (catalog: Exposed load latency (synchronous loads))

- **Profiling signature:** Round 15 profile: stall_long_scoreboard 6.93 per issue-active - the top stall, 36% of warp samples - concentrated on the packed-word load in the line-by-line source report; smsp__warps_eligible stayed below 1 per scheduler.
- **Fix:** Before the barrier the block writes the current x float4 pair and dequantised weight words into shared memory, then immediately issues the loads for the next group: two 16-byte LDG for x (nx0/nx1) and the two packed words (wpf0/wpf1, advanced by wstep = 16*n). The values are consumed only after the tensor-core phase, so their latency is covered by the whole mma phase and they cost registers instead of a second shared buffer.
- **Why it helps:** A synchronous global->shared copy exposes the full memory latency; issuing the next tile's loads one phase early lets the LSU work overlap the tensor phase, which is what removed long-scoreboard as the dominant stall (6.93 -> 0.95 per issue-active in round 27).
- **First used in round 7:** 0.1045 ms, 48.72x over round 0

## 5. Bit-cast half2 in the nibble dequant (new, not in the catalog)

- **Profiling signature:** Round 18 profile: PRMT 2.42M and HADD2 1.11M per launch, ALU pipe 18.8% busy and competing with the LSU pipe (42%) for the same issue slots; the dequant cost ~26 instructions per packed word instead of the 15 the algorithm needs. After the change (round 27): PRMT 1.41M, SHF 1.56M -> 0.40M, total instructions 14.57M -> 13.08M, duration 37.4 -> 33.4 us.
- **Fix:** The 32-bit value produced by __byte_perm already holds the two halves in the right order, so it is reinterpreted with a bit-cast (u32_as_h2, `*reinterpret_cast<const __half2*>(&u)`) before the single __hsub2 that removes the 1032 bias, instead of being rebuilt with __halves2half2(__ushort_as_half(lo), __ushort_as_half(hi)).
- **Why it helps:** The rebuild forced the compiler to emit ~8 extra byte-permute/select instructions per packed word; the bit-cast is free, so the dequant drops from ~26 to ~15 instructions per word and stops stealing issue slots from the ldmatrix stream.
- **First used in round 27:** 0.0512 ms, 105.90x over round 0

## 6. 4-bit weights expanded only in registers (catalog: Over-wide data types)

- **Profiling signature:** dram__bytes_read.sum = 23.79 MB for the whole launch, i.e. exactly the packed n*k/2 = 22.5 MiB weight footprint plus the 0.5 MB x tile; dram__bytes_write.sum = 0. No FP32 or FP16 copy of the weights exists anywhere, and smsp__sass_thread_inst_executed_op_dfma_pred_on = 0.
- **Fix:** The kernel loads one uint32 (8 nibbles) per thread per 8-k slice and expands it with __byte_perm against the constant 0x64646464 into eight FP16 values of (nibble - 8), one __hsub2 removing the bias. The widened values live only in registers until they are written to the shared tile; the 4-bit packing is never undone in memory.
- **Why it helps:** Keeping the weights 4-bit in DRAM and expanding them in registers cuts the DRAM read to the minimum 22.5 MiB instead of 90 MiB for FP16 or 180 MiB for FP32, and the expansion is a handful of PRMT instructions per eight weights.
- **First used in round 2:** 0.2744 ms, 18.64x over round 0

## 7. Coalesced weight/scale repack in the untimed prepare pass (catalog: Uncoalesced access)

- **Profiling signature:** In round 27 the timed kernel issues 704k global load requests for 3.15M L1 sectors, i.e. 4.5 sectors per request at 128 B per warp - the fully coalesced ideal. The natural [col][word] layout of qweight would make one warp's 32 threads walk 32 different rows of n*4 bytes (32 sectors per request).
- **Fix:** prepare_w4a16_weights (run once per process, not timed) launches w4a16_repack_kernel to transpose qweight into packed_w as [k-word][col] and scales into packed_s as [group][col]. The timed kernel then reads the weight tile as 32 consecutive uint32 for 32 consecutive columns, and each lane's scale pair as one 32-bit load.
- **Why it helps:** The GEMM's weight access is inherently strided (one k-word per column); moving the transpose into an untimed prepass turns every weight fetch in the hot kernel into a fully coalesced 128-byte transaction.
- **First used in round 2:** 0.2744 ms, 18.64x over round 0

## 8. Padded shared strides (LDX = 136) (catalog: Bank conflicts)

- **Profiling signature:** l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum = 44,160 against 7.18M shared wavefronts (0.6%), and in the round-27 source report L1 Wavefronts Shared equals L1 Wavefronts Shared Ideal on every LDSM and STS line. Round 9, before the padding/store remap, had 10.87M wavefronts with 3.2M excessive.
- **Fix:** Both shared tiles are declared with a row stride of LDX = 136 halves (128 used, 8 halves of padding) instead of 128, and the weight tile is written by lanes that walk contiguous columns (tid % 80 selects the column, tid / 80 the word row) so each 16-byte STS covers one row segment.
- **Why it helps:** The 16-byte pad shifts each row by four 4-byte banks, so a column-wise ldmatrix or a warp's row-crossing store hits 32 distinct banks instead of aliasing onto a few, keeping every shared access at its ideal wavefront count.
- **First used in round 2:** 0.2744 ms, 18.64x over round 0

## 9. Shared-staged epilogue with vectorised stores (catalog: Uncoalesced access)

- **Profiling signature:** l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum = 44,032 sectors for the 64 x 11008 x 2 B = 1.41 MB output, i.e. exactly the minimum number of 32-byte sectors, with dram__bytes_write ~ 0 after L2 write-back; the store requests are 2,752, i.e. 128 B per warp.
- **Fix:** Each warp dumps its 16x16 FP32 accumulator with wmma::store_matrix_sync into the x staging tile that is free after the last group, then every lane converts eight floats to __half2 and issues one 16-byte STG (float4) per row segment, guarded by a scalar tail loop for the final partial columns of n.
- **Why it helps:** The accumulator fragment layout scatters each lane's eight values across two rows and two column pairs, so a direct store would be strided; going through shared memory re-groups them into contiguous 16-byte stores that hit the minimum sector count.
- **First used in round 2:** 0.2744 ms, 18.64x over round 0
