# Strategies in the fastest kernel of memory_w4a16_gemm_m64

Fastest kernel: round 23, 0.04813 ms, 114.41x over round 0. Written by the single agent after the last round.

## 1. Exact integer dequant with FP32 group-scale fold (new, not in the catalog)

- **Profiling signature:** With the naive fp16 operand ((q-8)*s computed in __half2) the correctness check reported exactly 1 wrong output of 704512: outputs[1068]: -28.984375 != -29, i.e. a 1-ULP difference. The kernel is otherwise fully FP32-accumulated, so that single rounding was the only deviation from the exactly-rounded reference.
- **Fix:** The tensor-core B operand is the exact integer (nibble-8) in FP16, which is exactly representable, so no rounding happens before the mma. The per-128 scale is factored out into a second FP32 accumulator set accg[4][4]; every second 64-wide stage (one 128-wide group) the fold does acc += accg*scale in FP32 and the next group's first mma writes with a zero C operand.
- **Why it helps:** FP16 has 11 bits of mantissa: the products (q-8)*s were rounded to fp16 before entering the mma, which occasionally changes the final FP32 sum by an ULP. Multiplying the accumulated integer dot product by the scale once in FP32 keeps the error at fp32 level so the result matches the exactly-rounded reference, and it removes the fp16 multiply from the inner loop.
- **First used in round 2:** 0.06349 ms, 86.02x over round 0

## 2. Weights prepacked into mma-fragment order (new, not in the catalog)

- **Profiling signature:** Baseline round 0 (5111 us) read the weights as qweight[col][k/8] with one thread per output column and scalar nibble extraction; the profile of the tensor-core version shows the weight stream is the DRAM limit: dram__bytes_read.sum = 23.79 MB (the 21.5 MB weight minimum plus 1.9 MB of x) and DRAM Throughput rising to 73.76% of peak once the layout was fixed.
- **Fix:** prepare_w4a16_weights (untimed) runs repack_w4a16_kernel, which rewrites the int4 weights into [block][stage][group][lane][4 k-tiles] uint16 words. Inside a 64B record byte 2*j holds the nibble pair of word 2*t16 byte j and byte 2*j+1 the pair of word 2*t16+1, so the 8 halves an mma B fragment needs for a 16-wide k tile are already in the right lane order.
- **Why it helps:** It turns the B operand of mma.m16n8k16 into a straight copy: a lane's whole 64-k stage of weights is 8 contiguous bytes, so the kernel needs no lane-dependent gather, no nibble shuffling across lanes and no transpose in shared memory. Because it happens once in the untimed prepare, the layout change costs nothing at run time.
- **First used in round 2:** 0.06349 ms, 86.02x over round 0

## 3. Tiled M=64 GEMM with register blocking (catalog: Missing reuse)

- **Profiling signature:** Occupancy is capped by the work partition: with one warp per 8 columns the whole grid holds n/8 = 1376 warps, i.e. 9.7 warps/SM (Achieved Active Warps Per SM 9.9, Theoretical Occupancy 20.83%). Every m-split variant that raised the warp count measured slower (73.7, 56.3, 63.0, 52.2, 54.3, 53.1 us vs 48.1 us), because they duplicate cp.async counts and instructions.
- **Fix:** A block owns the full M=64 tile and 80 columns: 10 warps of 8 columns each, each warp holding 4 m16 tiles x 1 n8 tile = 16 FP32 accumulators in registers. x is staged in shared once per block and reused by all 10 warps and all 4 m16 tiles. grid = ceil(n/80) = 138 blocks with 320 threads, so exactly one block per SM (Waves Per SM 0.97) and no tail wave.
- **Why it helps:** Each staged x tile feeds 10 warps and each staged weight byte feeds all 64 rows, so both operands are reused out of shared memory instead of DRAM; keeping m whole avoids duplicating the weight stream and the per-stage instruction overhead, and 138 blocks map exactly onto the 142 SMs.
- **First used in round 2:** 0.06349 ms, 86.02x over round 0

## 4. Deep multi-stage cp.async pipeline (catalog: Exposed load latency (synchronous loads))

- **Profiling signature:** Before the pipeline the stall profile was latency bound: smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio 0.18-1.04 with only 5 warps/SM, and the round-2 kernel with 7 stages already moved DRAM from 40.81% to 61.72%. The 8-stage version reaches DRAM Throughput 73.76% with 23.79 MB of reads.
- **Fix:** The main loop runs kKTile=64-wide stages through kStages=8 shared buffers (99.3 KB of dynamic shared memory): prologue issues 7 commit groups, the loop does cp.async.wait_group(kStages-2) then __syncthreads(), and refills the buffer freed kStages-1 stages earlier with 4 x cp_async16 (x) and one cp_async8 (weights) per thread.
- **Why it helps:** Seven groups stay in flight per warp, so the 21.5 MB weight stream is fetched with enough memory-level parallelism to keep DRAM busy while the tensor cores consume the previous stages; the wait only blocks on data that is already 6 stages old, and one barrier per stage covers both operands.
- **First used in round 2:** 0.06349 ms, 86.02x over round 0

## 5. LDS.64 single-vector weight fragment (catalog: Unvectorized loads)

- **Profiling signature:** The B fragment used to be read as four scalar LDS.32 per lane per stage; the shared/LSU path was the second-hottest pipe (l1tex__data_pipe_lsu_wavefronts 50.3% of peak, sm__inst_executed_pipe_lsu 33.9% elapsed) with mio_throttle 2.54 and short_scoreboard 1.15. After the change mio_throttle fell to 1.24 and the time went 49.056 -> 48.128 us.
- **Fix:** The packed layout puts a lane's four 16-bit weight words for a whole stage contiguously, so staging is a single 8-byte cp.async per lane (all 32 lanes, 2560 contiguous bytes per block-stage) and the read is one uint2 load: unsigned pw[4] = {bv.x&0xFFFF, bv.x>>16, bv.y&0xFFFF, bv.y>>16}.
- **Why it helps:** One 8-byte shared load replaces four 4-byte loads per lane per stage, cutting the shared-load instruction count by 4x and the LSU/MIO request pressure that was throttling issue; the four words arrive as a single coalesced 256-byte warp transaction.
- **First used in round 23:** 0.04813 ms, 114.41x over round 0

## 6. Sequential per-block weight stream (new, not in the catalog)

- **Profiling signature:** With a global [k/16][n/8] layout each block read 64-byte records strided 88 KB apart across all 1376 column groups; DRAM Throughput was stuck at 61.72%. With the block-major stream it rose to 73.76% while dram__bytes_read.sum stayed at 23.79 MB, and lts__t_sector_hit_rate.pct was 82.6% (x re-reads served by L2).
- **Fix:** The repack writes the weights block-major, [block][stage][group][lane][4 k-tiles], so each of the 138 blocks owns one contiguous ~160 KB stream. The kernel walks it with a hoisted base (blockIdx.x*(k/64)*10*256) and a per-stage step bStep = (glast+1)*256, where glast accounts for the final block's 6 real groups instead of 10.
- **Why it helps:** Every block reads its weights strictly sequentially in stage order, so the 138 concurrent streams are each linear instead of interleaved 64-byte chunks, which restores DRAM page locality and lifts achieved bandwidth without changing a single byte of traffic.
- **First used in round 21:** 0.04914 ms, 111.48x over round 0

## 7. Warp-private weight staging (catalog: Producer-consumer conflicts)

- **Profiling signature:** The barrier was one of the top three stalls (smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio 0.92 in round 2, 1.18-2.30 later) and only 5 warps/SM were resident: every warp waited for a block-wide weight stage produced cooperatively by all threads.
- **Fix:** Each warp owns one 8-column group and stages only that group's 256 bytes per stage (bS = Bs + warp*256 + lane*8, guarded by lane < 16), while all 320 threads cooperatively stage only the shared x tile. The block barrier therefore covers x only; a warp's weights are in its own buffer slot.
- **Why it helps:** A warp no longer depends on other warps' weight loads, so the barrier wait shrinks and the weight cp.async issues from the same warp that will consume it; it also removed the need for a separate weight barrier while keeping the block-wide reuse of x.
- **First used in round 4:** 0.05325 ms, 102.78x over round 0

## 8. Overhead-free hoisted inner loop (new, not in the catalog)

- **Profiling signature:** The per-line source table showed about 200 issued instructions per 64-k stage for only 16 mmas, with roughly 118 of them on modulo, cvta, predicate and bookkeeping lines (e.g. 1.41M on the ldmatrix asm alone, 0.96M on the cp.async loop, 0.53M on a per-stage modulo, 0.44M on st % kStages). smsp__inst_executed.sum was 17.10M and Issued Ipc Active 0.80.
- **Fix:** All addresses are computed once before the loop: aS[4]/aG[4] arrays of shared and global x addresses, aDoLast for the masked tail chunk, bG/bS/bStep for the weights, and aBase/aMStep so each ldmatrix is aBase + bf*kAStage + ks*32 + mi*aMStep. The stage loop has no modulo, no __cvta_generic_to_shared and no per-chunk predicate.
- **Why it helps:** Instructions per stage fall to the essential ones (4 ldmatrix + 4 mma + dequant + 5 cp.async), which cut smsp__inst_executed.sum from 17.10M to 10.01M and the profiled duration from 45.0 to 38.5 us: the kernel was issue/latency bound, so removing bookkeeping directly buys throughput.
- **First used in round 7:** 0.05018 ms, 109.21x over round 0

## 9. 5-op PRMT+LOP3 magic-constant dequant (new, not in the catalog)

- **Profiling signature:** The dequant lines were 6.1% + 6.1% of all issued instructions (1.06M each of 17.1M) in the 7-op byte_perm form, and the ALU/FMA path showed math_pipe_throttle as the top stall at 3.96 with sm__inst_executed_pipe_alu 13.2% and sm__inst_executed_pipe_fma 4.4% of elapsed. The 5-op form cut smsp__inst_executed.sum from 10.01M to 9.15M.
- **Fix:** For each 16-bit packed word p, q = p>>4, then b0 = hsub2(lop3_nib(prmt(p,q,0x0400)), magic) and b1 = hsub2(lop3_nib(prmt(p,q,0x0501)), magic), where lop3_nib is lop3.b32 r, a, 0x000f000f, 0x64006400, 0xEA and magic is the __half2 constant 1032.0. The PRMT selectors pair nibble k with k+8 and k+1 with k+9, which is the fragment order mma.m16n8k16 expects.
- **Why it helps:** Two int4 nibbles become one FP16 pair per instruction: PRMT gathers the bytes, LOP3 does the mask and the 0x6400 exponent insert in a single ternary logic op, and the hsub2 with 1032.0 applies the required -8 and strips the exponent bias, so a whole B fragment costs 5 instructions with no conversions.
- **First used in round 9:** 0.05018 ms, 108.63x over round 0

## 10. cp.async scale staging in pipeline group 0 (catalog: Exposed load latency (synchronous loads))

- **Profiling signature:** The 160 scale halves were originally fetched with scalar global loads before the pipeline started, costing exposed DRAM latency at the head of every block; the fix moved the measured time from 50.096 to 49.152 us (about 1.9%) with long_scoreboard already down to 0.34.
- **Fix:** The scales are staged by cp.async as 320 16-byte chunks (4 chunks of 8 halves per column, Ss laid out [column][group]) issued inside the s == 0 prologue iteration, so they travel in pipeline commit group 0 alongside the first x and weight stages, and the in-range column clamp is applied per chunk.
- **Why it helps:** No thread blocks on a scalar scale load before the weight stream starts: the scales arrive with the first pipeline stage and are already resident in shared memory by the time the first 128-wide group needs folding, which removes a serial DRAM round trip from the head of all 138 blocks.
- **First used in round 15:** 0.04915 ms, 110.19x over round 0
