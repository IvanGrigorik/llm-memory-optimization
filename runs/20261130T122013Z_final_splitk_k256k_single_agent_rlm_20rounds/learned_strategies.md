# Strategies in the fastest kernel of gemm_splitk_k256k

Fastest kernel: round 4, 2.676 ms, 14.46x over round 0. Written by the single agent after the last round.

## 1. Two-stage cp.async pipeline over k-tiles (catalog: Exposed load latency (synchronous loads))

- **Profiling signature:** Round 0 (38.75 ms, 14.2 TFLOP/s) copied A/B into shared memory with synchronous half loads and a __syncthreads between load and use, so every k-step exposed DRAM latency; smsp__inst_executed_op_ldgsts.sum was 0. After the change round 4 runs sm__pipe_tensor_cycles_active_v2 at 83.4% of peak with smsp__average_warps_issue_stalled_long_scoreboard at 0.44 per issue-active (vs 49.0 in the de-pipelined flat-work-list variant).
- **Fix:** Shared memory holds STAGES=2 tiles of 48 KB. The prologue issues cp.async for stage 0 and cp_commit; each loop iteration does cp.async.wait_group 0 + __syncthreads, immediately issues the cp.async group for k-tile it+1 into the other stage, commits, and then runs the 4 ldmatrix/mma k-steps on the current stage. So the 48 KB load of tile k+1 is in flight during the whole mma body of tile k.
- **Why it helps:** The global->shared transfer is asynchronous and overlapped with the tensor-core work instead of blocking it; a warp only waits for the previous group, and the barrier is reached with the next tile already streaming in.
- **First used in round 1:** 5.998 ms, 6.45x over round 0

## 2. 16-byte-per-thread cp.async global loads (catalog: Unvectorized loads)

- **Profiling signature:** The round-0 kernel loaded one __half per thread per element (128 B per warp instruction, the narrow case) and stored to shared memory through registers. Round 1 onward issues smsp__inst_executed_op_ldgsts.sum = 16.8M 16-byte copies (512 B per warp instruction); round 4 moves 6.4 GB of A/B into shared memory with 12.6M such instructions and smsp__inst_executed_op_global_ld.sum = 0.
- **Fix:** Each thread copies 16 B with cp.async.cg.shared.global: 4 chunks per thread for the 256x64 A tile (a_row = tid>>3, chunk = tid&7, k stride 8 halves) and 2 chunks for the 64x128 B tile (b_row = tid>>4, chunk = tid&15, n stride 8 halves). Global and shared addresses are per-thread constants; the k-tile and stage advance them by fixed offsets.
- **Why it helps:** One 128-bit request per thread makes each warp instruction a fully coalesced 512 B transfer, so a quarter as many memory instructions and LSU issue slots are needed per byte, and the loads bypass L1 (cg) straight into shared memory.
- **First used in round 1:** 5.998 ms, 6.45x over round 0

## 3. XOR-swizzled 16-byte-chunk shared layout (catalog: Bank conflicts)

- **Profiling signature:** Round 1's padded shared tiles (40 halves per A row) made the cp.async stores non-contiguous: smsp__sass_l1tex_data_pipe_lsu_wavefronts_mem_shared_op_ldgsts.sum = 213.9M for 16.8M instructions = 12.75 wavefronts per instruction against an ideal of 4, and l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum = 65,536. With the swizzle the same ratio is exactly 4.0 (67.1M / 16.8M) and round 4 shows l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum = 26,388 in total.
- **Fix:** A and B tiles are stored with no padding, as 16-B chunks whose chunk index is XORed with (row & 7): the cp.async destination is (row*chunks_per_row + (chunk ^ (row&7)))*16, and every ldmatrix address applies the same XOR to its chunk index (precomputed cx[4] for A, bb[4] for B).
- **Why it helps:** Rows stay 128 B-contiguous so each cp.async warp instruction writes exactly 4 ideal wavefronts, while the XOR permutation spreads the 8 rows that one ldmatrix touches over 8 different 128-B sectors, so the fragment loads are conflict-free without any shared-memory padding.
- **First used in round 2:** 2.842 ms, 13.61x over round 0

## 4. 256x128 block tile (32 output tiles) (catalog: Missing reuse)

- **Profiling signature:** Round 4 reads lts__t_sectors_srcunit_tex_op_read.sum = 201.3M sectors (6.44 GB) from L2 for a 1.07 GB unique footprint, with lts__t_sector_hit_rate 83.4% and dram__bytes_read.sum = 1.074 GB (the minimum). L2 read volume is (M/BM * N/BN)*(BM+BN)*K*2, so the earlier 128x128 tile needs 8.6 GB and the baseline 64x64 tile 17.2 GB for the same math.
- **Fix:** BM=256, BN=128, BK=64 with 512 threads; the grid is (N/BN, M/BM, SPLIT) = (8, 4, 4). Each block streams a 256x64 A slab and a 64x128 B slab per k-tile into shared memory and reuses them for the full 2x8 warp-tile grid.
- **Why it helps:** A larger block tile raises the reuse per byte staged in shared memory, cutting L2 (and DRAM) read traffic per FLOP; with 32 tiles instead of 64 the L2 read volume halves, which keeps L2 at 39% of peak instead of saturating it.
- **First used in round 4:** 2.676 ms, 14.46x over round 0

## 5. ldmatrix.x4 and x4.trans fragment loads (new, not in the catalog)

- **Profiling signature:** Shared-load pressure is the second limiter: round 3 (32x32 warp tiles) needed l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum = 268.4M wavefronts and its tensor pipe dropped to 72.5% of peak; round 4 needs 201.3M, and the source page reports L1 Wavefronts Shared equal to L1 Wavefronts Shared Ideal on every ldmatrix line (zero excess) with l1tex__data_pipe_lsu_wavefronts at 29% of peak.
- **Fix:** A fragments come from one ldmatrix.x4 per 16x16 warp-tile slice (two per k-step for the 32-row warp tile), and B fragments from two ldmatrix.x4.trans per k-step covering four 16-wide n-slices each (row-major B read transposed), i.e. 4 LDSM instructions per k-step feeding 16 mma.
- **Why it helps:** Using the widest ldmatrix form halves the number of shared-memory instructions and wavefronts needed to fill the same fragment registers, freeing MIO issue slots for the mma stream; .trans lets a row-major B tile feed the col-major B operand without a separate transpose.
- **First used in round 2:** 2.842 ms, 13.61x over round 0

## 6. 16 warps of 32x64 with 128 FP32 accumulators (new, not in the catalog)

- **Profiling signature:** smsp__inst_executed.sum is 300.2M in round 4 versus 411.2M with 32x32 warp tiles (round 3) and 615.2M for 128x32 warp tiles, which also spilled (Local Memory Spilling Requests 203.5M, tensor pipe 24.6%). Round 4 runs at 128 registers/thread, 1 block per SM, 16 warps, sm__pipe_tensor_cycles_active_v2 = 83.4% of peak.
- **Fix:** THREADS=512, warps laid out 8x2 with wm = warp>>1, wn = warp&1, so each warp owns a 32x64 output tile: acc[2][8][4] FP32 accumulators (128 registers), two A fragments and eight B fragments per k-step, and a 4-warp-per-scheduler distribution.
- **Why it helps:** A 32x64 warp tile makes the mma-to-ldmatrix ratio 16:4 while keeping the accumulator set at 128 registers (no spills), and 4 warps per scheduler means a warp blocked on tensor-pipe issue does not stall its scheduler's shared-memory issue.
- **First used in round 4:** 2.676 ms, 14.46x over round 0

## 7. Split-K=4 partials in scratch, vectorized reduce (catalog: Global atomics and cross-block exchange)

- **Profiling signature:** Round 1 profiled at 3.64 ms but the harness measured 5.998 ms: the difference was the cudaMemsetAsync of C plus 4.2M scalar atomicAdds in the timed path (l1tex__t_requests_pipe_lsu_mem_global_op_red.sum = 65,536 requests, 3.2x ideal sectors). A later scalar-atomic variant measured 6.10 ms. Round 4 with scratch partials plus a float4 reduce measures 2.676 ms.
- **Fix:** The k range is cut into SPLIT=4 chunks, one per blockIdx.z, so 128 blocks cover the grid. Each block writes its 256x128 partial tile to its own 4 MB plane of a __device__ scratch buffer with plain float2 stores, and a second kernel with one float4 per thread sums the 4 planes into C. No atomics and no cudaMemsetAsync anywhere in the timed path.
- **Why it helps:** Splitting K raises the block count from 32 to 128 so all SMs get work on this long-reduction shape, while private scratch slots and a streaming float4 reduction replace serialized global atomics (and the C zeroing pass they require), which together cost more than the gemm itself.
- **First used in round 2:** 2.842 ms, 13.61x over round 0
