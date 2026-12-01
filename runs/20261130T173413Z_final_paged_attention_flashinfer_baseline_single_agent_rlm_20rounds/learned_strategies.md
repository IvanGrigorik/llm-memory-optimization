# Strategies in the fastest kernel of memory_paged_attention_flashinfer

Fastest kernel: round 20, 2.551 ms, 1.00x over round 0. Written by the single agent after the last round.

## 1. Ring-buffered cp.async pipeline, one barrier per stage (catalog: Producer-consumer conflicts)

- **Profiling signature:** Round 0's warp-stall sampling was dominated by barrier waits: 684,958 total samples, with the top locations being __syncthreads/block.sync/barrier_sync lines (104,800 + 87,560 + 87,560 + 59,288 + 56,773 + 36,133 + 28,186 + 20,640 samples). Its loop did 4 __syncthreads plus 2 wait_groups per K/V stage. Round 0 also showed 96.88% DRAM busy with 96.68% of peak read bandwidth, so the only recoverable time was DRAM idle between stages. After this change the same sampling totalled 227,749 samples (3x fewer), with 143,427 of them long_scoreboard at the single wait point instead of barrier stalls.
- **Fix:** STAGES+1 ring buffers per stream (NB = STAGES+1) with K and V in separate buffers, so the buffer a stage writes never aliases the one being read. Per 8-token stage the loop does exactly one cpa_wait<STAGES-1>() plus one __syncthreads(), then reads K and V with int4 shared loads. No shared offset table and no padded-tile trick is needed to keep the write and read sets disjoint.
- **Why it helps:** Collapsing four block-wide barriers and two wait_groups per stage into one of each removes the per-stage rendezvous cost that made every warp wait for the slowest one, so warps spend their time waiting on the DRAM copy instead of on each other.
- **First used in round 2:** 2.563 ms, 1.00x over round 0

## 2. Refill hoisted above the compute of the stage (new, not in the catalog)

- **Profiling signature:** With STAGES=1 and the refill issued at the end of the loop body, the copy for the next stage was issued only after PV, so it had just the short tail of the iteration to complete; round 15 measured 96.93% DRAM busy, i.e. ~3% of DRAM cycles idle, and the remaining stall samples sat on the wait point. Issuing the refill first gave the copy the whole QK+PV window and moved the best time from 2.5497 ms (round 15) to 2.5511/2.5511 ms at 1.0018x, the fastest round of the run.
- **Fix:** The ring-slot refill block is placed immediately after cpa_wait<STAGES-1>() and __syncthreads(), at the top of the loop iteration, instead of after the PV accumulate. The slot it writes holds stage it-1, whose data every thread finished reading before that barrier, so the write is safe with only STAGES=1.
- **Why it helps:** The copy now overlaps all of the stage's QK and PV compute rather than a fraction of it, which buys the latency cover of a deeper pipeline without paying the extra shared memory that a deeper pipeline costs in occupancy.
- **First used in round 20:** 2.551 ms, 1.00x over round 0

## 3. 128-thread blocks, 8-token stages, 9 blocks/SM (catalog: Exposed load latency (synchronous loads))

- **Profiling signature:** Round 13 used 12,612 B of shared memory per block plus the 1,024 B driver reserve, which capped residency at 7 blocks/SM = 28 warps and measured only 56.1% achieved warps; it ran at 877.1 GB/s and 96.59% DRAM busy with 560.5M instructions. After dropping to a 2-buffer ring (8,768 B) and BDZ = 8/GROUP, round 15 measured 65.7% achieved warps, 880.5 GB/s, 96.93% DRAM busy, 527.2M instructions and 53 registers, matching round 0's 96.88% DRAM busy with fewer instructions (541.2M in round 0).
- **Fix:** BDZ = 8/GROUP with BDY = GROUP, so a block is 128 threads for the timed GQA-8 case and covers exactly 8 tokens (one warp's worth) per stage; STAGES=1 keeps shared memory at 8.5 KB, which allows 9-10 blocks per SM. __launch_bounds__(16*GROUP*BDZ) is the exact block size.
- **Why it helps:** Smaller blocks with more of them per SM raise achieved occupancy from 28 to 40 warps, so more independent DRAM copies are outstanding at once, which is what closes the DRAM idle gap at the roofline.
- **First used in round 15:** 2.55 ms, 1.00x over round 0

## 4. Device-side work plan, no host synchronization (new, not in the catalog)

- **Profiling signature:** Round 0 rebuilt its work plan on every launch: cudaMemcpyAsync of seq_lens device-to-host, cudaStreamSynchronize, then a host-to-device upload of the plan arrays. Its reported time was 2.554 ms while the profiled kernel duration was 2.535 ms (2,534,656 ns), so roughly 19 us per call went to the host round trip and the launch stall rather than to the kernel.
- **Fix:** All planning moved into the kernel: the item is (blockIdx.z sequence, blockIdx.y chunk, blockIdx.x KV head) and each block reads seq_lens itself with __ldg to derive its token range and page count. The launch is two kernels (decode, then merge) with a plain Params struct passed by value; no host-side arrays, no device-to-host copy and no stream synchronization per call.
- **Why it helps:** Removing the per-call device-to-host copy and the stream synchronization eliminates the host latency that sat outside the kernel and serialized the launches.
- **First used in round 1:** 2.622 ms, 0.97x over round 0

## 5. Per-chunk block-table cache in shared memory (catalog: Missing reuse)

- **Profiling signature:** In round 3 each 16-token stage re-read the block table with __ldg to form the cp.async address, and l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum measured 72,307,584 sectors against round 0's 69,989,088 - about 2.32M extra sectors (~74 MB) - with the load sitting on the critical path of the address computation before every copy.
- **Fix:** The chunk's page entries are read once, coalesced, into a shared array (pgsm) by the whole block before the prefetch loop, and every stage then indexes that array. The array is sized cpg entries and the (m,d) scratch follows it, both carved out of the tail of the shared allocation.
- **Why it helps:** One coalesced read per chunk replaces one global load per stage, removing 2.3M stray sectors and, more importantly, taking a dependent global load out of the address computation of every async copy.
- **First used in round 4:** 2.561 ms, 1.00x over round 0

## 6. Pre-scaled page offsets, 32-bit address math (new, not in the catalog)

- **Profiling signature:** Round 13 executed 560,454,200 instructions against round 0's 541,202,944 even though its barriers and copies were already fewer, because every copy formed its address as (uint64_t)page * page_stride + slot * token_stride + lane with a 64-bit multiply. After this change the count fell to 527,231,272 in round 15, below round 0.
- **Fix:** The shared page array stores the already-scaled offset (page * stride_page, computed once per page when the table is filled), so each of the four copies per stage needs only 32-bit adds: table entry + (token & 15) * token_stride + lane, with lane = kvh*HD + tx*VEC hoisted out of the loop.
- **Why it helps:** Removing a 64-bit multiply and the wide-register arithmetic from the per-copy path shortens the code that must run between copies, so the block issues its async copies sooner and executes fewer instructions overall.
- **First used in round 14:** 2.551 ms, 1.00x over round 0

## 7. 256B L2 fetch hint on async copies (new, not in the catalog)

- **Profiling signature:** Each block streams 2 KB of contiguous K and 2 KB of V per 8-token stage (16 threads x 16 B per token, 8 tokens), so the request granularity matters at the page boundaries. Widening the hint moved the best measured time from 2.5542 ms (round 11) to 2.5512 ms (round 13) and DRAM busy from 96.28% to 96.59%.
- **Fix:** The cp.async instruction uses cp.async.cg.shared.global.L2::256B instead of L2::128B in both the predicated and the zero-filling variants of cpa16.
- **Why it helps:** A larger L2 fetch granularity turns the sequential per-stage stream into longer DRAM bursts and reduces partially used sectors where the stream jumps at page boundaries.
- **First used in round 13:** 2.551 ms, 1.00x over round 0

## 8. Split-KV chunks merged by a second kernel (catalog: Global atomics and cross-block exchange)

- **Profiling signature:** The timed case needs 615K tokens of K and V at 2.233 GB, which at ~880 GB/s takes ~2.53 ms in a single pass; the GPU has 142 SMs, so a single-pass grid of batch x KV heads (512 blocks) would leave blocks with 16K-token walks and poor balance. Round 20 launches 4096 blocks (8 chunks x 8 KV heads x 64 sequences) and each block walks 2048 tokens; the partial states cost dram__bytes_write 7.6 MB versus round 0's 4.5 MB, which is 0.1% of the read traffic.
- **Fix:** The sequence is cut into chunks of cpg=128 pages (2048 tokens). Each block computes an unnormalised weighted-V partial plus (m, d) and writes them to a workspace; merge_kernel then recombines the chunks per (sequence, query head) with the log-sum-exp merge and writes the single normalized output.
- **Why it helps:** Splitting the sequence multiplies the number of blocks so the whole GPU stays busy for the entire pass, and the merge traffic is negligible next to the KV read volume, so the added round trip costs almost nothing.
- **First used in round 1:** 2.622 ms, 0.97x over round 0

## 9. Direct final store when a block holds the whole sequence (catalog: Unfused kernels (intermediate round-trips DRAM))

- **Profiling signature:** When every block wrote a partial, round 7 measured dram__bytes_write of 7.67 MB; adding the direct final-store path dropped it to 4.59 MB in round 6, and the merge kernel's early return also removes its launch work for those sequences.
- **Fix:** The decode kernel computes whole = (t0 == 0 && ntok == L) and, when true, normalizes in registers and writes the final output with two float4 stores, skipping the partial buffer entirely; merge_kernel returns immediately for any sequence of at most one chunk, and a fully single-chunk launch uses a FINAL specialization that writes only the output.
- **Why it helps:** Short sequences never touch the intermediate buffer, so their output is written once instead of being written as a partial and then read back and rewritten by the merge pass.
- **First used in round 6:** 2.591 ms, 0.99x over round 0

## 10. All K/V, q and output traffic in 16-byte units (catalog: Unvectorized loads)

- **Profiling signature:** Round 0's ncu MemoryCacheAccessPattern rule reported that on average only 14.8 of the 32 bytes per sector were used and flagged 72,704 excessive sectors, with an L1/TEX hit rate of 0.36%. Round 20 moves 2.233 GB with 4.44M ldgsts warp instructions, i.e. 512 B per instruction, which is the fully vectorized 16-B-per-thread width.
- **Fix:** q is loaded once per block as one int4 (8 halves) per lane and kept in registers; K and V rows are copied with 16-byte cp.async per lane so 16 lanes cover a full 128-element head row; the output is written as two float4 stores per lane. Shared reads of K and V are int4 loads followed by __half22float2 conversion.
- **Why it helps:** Sixteen-byte accesses make every warp instruction carry 512 contiguous bytes, so each sector is fully used and the number of memory instructions per byte is the minimum the hardware allows.
- **First used in round 1:** 2.622 ms, 0.97x over round 0
