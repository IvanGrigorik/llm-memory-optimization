# Strategies in the fastest kernel of memory_paged_attention_flashinfer

Fastest kernel: round 19, 2.523 ms, 1.01x over round 0. Written by the finder after the last round.

## 1. L2 policy: evict_first KV stream, evict_last partials (new, not in the catalog)

- **Profiling signature:** Round 14 profile: lts__t_sector_hit_rate.pct = 0.21% while dram__bytes_write.sum = 4.54 MB of tmp_v/tmp_s partials were written by the main kernel and read back by the merge kernel: the zero-reuse 2.2 GB KV stream evicted them. After the change (round 16): dram__bytes_write.sum 2.68 MB, dram__cycles_active 96.91% -> 97.09%, kernel 2.5336 -> 2.5269 ms.
- **Fix:** cp_async::pred_load_128b emits `createpolicy.fractional.L2::evict_first.b64` in an asm block and `cp.async.cg.shared.global.L2::cache_hint ..., pa_pol` for every K and V row; the partial stores use st_global_evict_last_v4/f32 (`createpolicy.fractional.L2::evict_last` + `st.global.L2::cache_hint`), keeping the 0/16 zero-fill, the @p predicate and the tz==0 guard.
- **Why it helps:** The KV lines are streamed exactly once, so marking them evict-first stops them from thrashing L2, while the small partial block stays resident; the merge kernel then reads its input from L2 instead of DRAM, removing ~4.5 MB of DRAM read and the L2 misses behind it.
- **First used in round 16:** 2.534 ms, 1.00x over round 0

## 2. Plan-free static grid from blockIdx (new, not in the catalog)

- **Profiling signature:** Round 0 paid 14.7 us per call outside the main kernel (total 2.547 vs kernel 2.5323 ms) for a D2H seq_lens copy + cudaStreamSynchronize + host plan + H2D; rounds 3-12 replaced that with a plan recomputed in every block, and round 13 measured the plan itself: total-minus-kernel 15.4 -> 6.2 us, kernel 2.5528 -> 2.5528 with grid 2048 instead of a plan-sized grid.
- **Fix:** No plan anywhere. `constexpr uint32_t kPA_CHUNK_TOKENS = 4096`; host launches `dim3(batch_size, num_kv_heads, chunks_per_seq)` with `chunks_per_seq = max(1, ceil_div(max_pages_per_seq, kPA_CHUNK_TOKENS/PA_PAGE_SIZE))`. The kernel reads `batch_idx = blockIdx.x`, `kv_head_idx = blockIdx.y`, `chunk_idx = blockIdx.z`, one `__ldg(seq_lens+batch_idx)`, `chunk_start = chunk_idx*kPA_CHUNK_TOKENS`, a uniform `if (chunk_start >= len_b) return;`, `chunk_size = min(kPA_CHUNK_TOKENS, len_b-chunk_start)`; no plan kernel, no int workspace, no host sync, no per-block binary search, no shared publish, no barrier before the first cp.async.
- **Why it helps:** Every block derives its work in a handful of integer ops, so the launch stream is one kernel plus one lean merge with no host round trip and no serialized prologue; 4096-token chunks keep the useful blocks (1296 of 2048 launched) large enough that block overhead stays negligible.
- **First used in round 13:** 2.559 ms, 1.00x over round 0

## 3. Batch-fastest grid order (new, not in the catalog)

- **Profiling signature:** With chunk-fastest ordering the static per-SM token load (modelled from the plan formula and the length distribution over 5 seeds) was max/mean 1.344/1.301/1.326/1.319/1.336; flipping the order gives 1.237/1.267/1.312/1.273/1.297. Measured: kernel 2.5293 -> 2.5202 ms, dram__cycles_active 97.0% -> 97.35%.
- **Fix:** Host launches `dim3(batch_size, num_kv_heads, chunks_per_seq)` and the kernel takes `batch_idx = blockIdx.x`, `kv_head_idx = blockIdx.y`, `chunk_idx = blockIdx.z`; the partial index stays `item = (batch_idx*chunks_per_seq + chunk_idx)*num_kv_heads + kv_head_idx` (chunks_per_seq passed in Params).
- **Why it helps:** A sequence's chunks are 512 blocks apart in the launch order instead of 8 neighbouring ones, so they land on widely separated SMs; the per-SM byte load is flatter and the DRAM stream stays saturated until the end instead of draining on a few SMs that hold the long sequences.
- **First used in round 19:** 2.523 ms, 1.01x over round 0

## 4. Two-stage cp.async pipeline at ten blocks/SM (catalog: Exposed load latency (synchronous loads))

- **Profiling signature:** Round 0's stalls were stall_long_scoreboard 25.0 cycles/issue and stall_barrier 16.9 (56% + 22% of samples) with only 0.16 eligible warps per scheduler and 80 KB of KV in flight per SM; the geometry sweep measured kernel 2.5323 (8 blk/SM, 2 stages), 2.5464 (7 blk/SM, 3 stages), 2.5666 (8 blk/SM), 2.5202 (10 blk/SM, 2 stages).
- **Fix:** NUM_STAGES_SMEM = 2 with 128-bit `cp_async::pred_load` for K (kNoFill) and V (kFillZero), one commit_group per K and per V per stage, `cp_async::wait_group<2*num_stages_smem-1>()` (i.e. 3) before consuming a stage and a second `block.sync()` before refilling it; `bdx=16` x `vec_size=8` (128-bit per thread), `bdy=GROUP_SIZE`, `bdz = max(128, bdx*bdy)/(bdx*bdy)`, dynamic smem 8256 B so the occupancy API returns 10 blocks/SM.
- **Why it helps:** Ten resident blocks with two 4 KB stages each keep 80 KB of KV loads in flight per SM, so a warp that waits on its shared-memory consumer is covered by nine other blocks' async loads; this is what keeps DRAM at 97.35% instead of idling behind a single synchronous copy path.
- **First used in round 14:** 2.542 ms, 1.00x over round 0

## 5. 32-bit KV page offsets to free shared memory (new, not in the catalog)

- **Profiling signature:** Round 10's per-block offset table was `size_t` (8 B per entry): dynamic smem 13332 B gave only 7 blocks/SM (sm__warps_active 51.7%, dram__cycles_active 96.6%). With 32-bit offsets the table is 512 B, smem 8704 -> 8256 B and the occupancy limit becomes 10 blocks/SM (63.4% active warps, 97.35% DRAM active).
- **Fix:** `kv_offset_smem` (and the register `kv_offset[tile_size_per_bdx]`) are `uint32_t`; `pa_kv_offset` returns a uint32 element offset (page*stride_page + kv_head*stride_h + (abs_tok & 15)*stride_n + tx*vec_size) and every pointer add casts it: `paged_kv.k_data + (size_t)kv_offset[j]`; smem_md_bytes/smem_size use sizeof(uint32_t).
- **Why it helps:** All offsets are below 4.29e9 (the cache is 2.5 GB), so halving the entry width is free and the freed shared memory buys a tenth resident block, i.e. 8 KB more in-flight KV per SM.
- **First used in round 12:** 2.568 ms, 0.99x over round 0

## 6. Register page offsets, no shared offset table (catalog: Bank conflicts)

- **Profiling signature:** Round 16 profile: l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum = 72.2 M and l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum = 87 K, plus a fastdiv refresh branch every 16 iterations, all serving the shared offset rotation. After the change (round 18): 70.0 M wavefronts, no refresh branch, smem 8704 -> 8256 B, kernel 2.5269 -> 2.5293 ms (neutral within noise) while freeing the shared memory the occupancy needs.
- **Fix:** The `kv_offset_smem` table, its prologue fill and the `(iter + num_stages_smem) % bdx == 0` refresh block are deleted; `pa_kv_offset<vec_size>(params, packed_page_iter_base, kv_head_idx, abs_tok, tx, last_indptr)` computes each thread's own offset in registers (page divmod replaced by shift/mask because PA_PAGE_SIZE is 16), with the same `page_iter < last_indptr` bound and `max(page,0)` clamp; the prologue's `block.sync()` is gone too.
- **Why it helps:** The shared table existed only to transpose the page-index computation across the 128 threads; lanes that compute the same offset are SIMD-redundant and the block_table read they issue is one broadcast sector, so the amortization bought nothing while costing shared traffic, bank conflicts and a branch in the hot loop.
- **First used in round 18:** 2.531 ms, 1.01x over round 0

## 7. Lean register-only merge, one warp per (seq, kv, head) (new, not in the catalog)

- **Profiling signature:** Round 8's merge kernel launched 2048 blocks x 64 threads with a 2-stage cp.async pipeline, shared staging and __syncthreads to combine ~2 partials of 512 B each, and the total-minus-kernel gap was 16.6 us; the register-only version cut that gap to 8.4 us (round 14) and 2.8 us (round 19), while round 9's fused single-launch alternative (atomics + fences) cost 2.4% (kernel 2.6065 ms, DRAM 94.3%).
- **Fix:** `paged_attention_merge_kernel`: grid = batch_size*num_kv_heads blocks, 32*min(GROUP_SIZE,8) threads; warp w owns group-local head `h = kv*GROUP_SIZE + w`, lane owns 4 dims. It derives `n_b = ceil_div(seq_lens[pos], kPA_CHUNK_TOKENS)` itself, then loops the partials with `#pragma unroll 4` using `__ldcg` for `S + item*num_qo_heads + h` (global head) and `V + (item*GROUP_SIZE + hh)*PA_HEAD_DIM` (group-local head), online-merges in registers and writes one float4 per lane; no shared memory, no barrier, no cp.async, `n_b == 0` writes zeros.
- **Why it helps:** The merge is a pure latency chain over a few hundred bytes per head, so it only needs independent loads and no staging: one warp per output row with four in-flight `__ldcg` loads finishes in a couple of microseconds and keeps the L2-resident partials out of DRAM.
- **First used in round 15:** 2.545 ms, 1.00x over round 0

## 8. Single-chunk sequences write the final output directly (new, not in the catalog)

- **Profiling signature:** With 4096-token chunks, sequences shorter than 4096 tokens (and every case of the batch-1/len-1 and short-sequence correctness sets) have n_b == 1: they would write a partial to tmp_v/tmp_s and have the merge copy it back. Round 9's profile of the fused variant showed the partial round trip plus merge epilogue as the only non-KV DRAM traffic (dram__bytes_write.sum 4.55 MB) and the reason the total sat ~15 us above the kernel.
- **Fix:** In the epilogue, after sync_state and the output transform: `if (n_b == 1) st.o.cast_store(params.o_final + (batch_idx*num_qo_heads + qo_head_idx)*head_dim + tx*vec_size);` and the merge kernel does `if (n_b == 1) continue;`; otherwise the partial goes to tmp_v/tmp_s with the evict_last store and `item = (batch_idx*chunks_per_seq + chunk_idx)*num_kv_heads + kv_head_idx`.
- **Why it helps:** When a sequence owns one chunk the block is the only writer of its (sequence, kv head) partial, so normalizing in place and storing to the real output removes a write and a read of the partials and the whole merge step for those sequences, with no cross-block synchronization.
- **First used in round 9:** 2.606 ms, 0.98x over round 0
