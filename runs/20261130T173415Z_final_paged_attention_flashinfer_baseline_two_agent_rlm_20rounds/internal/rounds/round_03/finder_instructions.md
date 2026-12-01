## Where we are (measured, do not re-derive)
Round 0 (2.547 ms) is the fastest. Its main kernel is 2.53 ms and reads `dram__bytes_read.sum = 2.2327 GB`, which is EXACTLY the unique K+V footprint (541K tokens x 8 kv heads x 128 dims x 2 B x 2 tensors): every byte is read once, zero amplification, 15.45 sectors per warp request (fully coalesced). DRAM is 96.96% of ncu's peak (883.5 of 911 GB/s) with `dram__cycles_active` 96.96% on EVERY DRAM instance, so the kernel itself is at the memory roofline; refresh overhead accounts for the rest. Round 1 (persistent + atomics, registers 72 -> 7 blocks/SM) and round 2 (all-kv-heads-per-block, 512 threads -> 16 warps/SM, DRAM 96.0%) both lost because they changed the kernel structure for nothing.
So this round: keep round 0's kernel body EXACTLY as it is and only delete the host overhead that round 0 still pays on every call: `cudaMemcpyAsync(seq_lens, D2H)` + `cudaStreamSynchronize` + the host-side plan + `cudaMemcpyAsync(H2D)` + two `cudaOccupancyMaxActiveBlocksPerMultiprocessor` queries. That is the only measured headroom left (2.547 total vs 2.53 kernel).

## What to build: start from round 0's file, and take ONLY the device plan from round 1
Copy from round 1's file (it compiles and is correct): `paged_attention_plan_kernel`, `PagedAttentionPlanScratchInts`, the cached `max_blocks`/occupancy helper, the `tmp_v`/`tmp_s` partial-state plumbing, and round 1's `PersistentVariableLengthMergeStatesKernel` fix that maps an item to its kv head (`head_idx / group`) and uses a chunk stride of `num_kv_heads * num_qo_heads`. Take NOTHING else from round 1: no persistent loop, no `work_counter`, no atomic queue.

Change the plan kernel to emit exactly one item per chunk (round 0's shape):
- `scratch[0] = n_chunks` (do not multiply by `num_kv_heads`), item index = `chunk * num_kv_heads + kv_head`.
- Choose `C` with round 0's binary search semantics: the smallest number of pages per chunk such that `n_chunks <= max_chunks`, where `max_chunks = max_blocks / num_kv_heads` (integer division) and `max_blocks = num_blocks_per_sm * num_sm` (cached). Use `min_num_pages_per_batch = max(128 / page_size, 1)` = 8 as the search floor, exactly like round 0's `PartitionPagedKVCacheBinarySearchMinNumPagePerBatch`. Clamp: if even `C = max_pages_per_seq` gives `n_chunks > max_chunks`, set `C = max_pages_per_seq` and let the kernel exit early (only possible for batch > max_chunks, not in the supported cases).
- Keep the balanced split `sp = j*pages_b/n_b`, `ep = (j+1)*pages_b/n_b`, `chunk_start = sp*16`, `chunk_end = min(ep*16, len_b)`, `chunk_seq`, `o_indptr[b] = base_b`, `o_indptr[batch] = n_chunks`.
- The plan kernel writes the chunk table, `o_indptr`, `n_chunks`; it does NOT need a work counter.

Host path per launch (no sync, no host plan, no H2D): `reserve` the int scratch for `max_chunks = max_blocks / num_kv_heads` chunks and the float scratch for `max_chunks * num_kv_heads * bdy * HEAD_DIM` + `max_chunks * num_kv_heads * num_qo_heads` floats; launch plan `<<<1, 256>>>`; launch `paged_attention_kernel<<<dim3(max_chunks, num_kv_heads), dim3(bdx, bdy, bdz)>>>`; launch the merge kernel. Always run the merge (there is no `split_kv` branch and no `tmp_v == nullptr` path).

## Main kernel: round 0's body, static grid, no loop
Grid is `(max_chunks, num_kv_heads)`; `by = blockIdx.y = kv_head_idx`, `bx = blockIdx.x`. First thing in the kernel:
```
const uint32_t n_chunks = *(params.n_chunks_ptr);
if (bx >= n_chunks) return;          // uniform, whole block leaves; no barrier follows
const uint32_t batch_idx    = params.chunk_seq[bx];
const uint32_t chunk_start  = params.chunk_start[bx];
const uint32_t chunk_size   = params.chunk_end[bx] - chunk_start;
```
Then round 0's code verbatim, with `chunk_start` replacing `kv_tile_idx * max_chunk_size`, `chunk_size` replacing `chunk_end - chunk_start`, `packed_page_iter_base = batch_idx * params.max_pages_per_seq * page_size + chunk_start`, `last_indptr = batch_size * max_pages_per_seq` (int32 arithmetic), and the partial store becoming
`tmp_v + ((bx * num_kv_heads + kv_head_idx) * bdy + ty) * HEAD_DIM + tx*vec_size` and
`tmp_s[(bx * num_kv_heads + kv_head_idx) * num_qo_heads + qo_head_idx] = st.get_lse()` (store it from `tz == 0` threads only, as now).

## Hard constraints (verify in the profile)
- Block shape, stage count, tile size and shared memory must stay exactly round 0's: `bdx=16, bdy=GROUP_SIZE, bdz = max(128, bdx*bdy)/(bdx*bdy)`, `NUM_STAGES_SMEM=2`, `tile_size_per_bdx` unchanged, dynamic smem ~9.2 KB.
- `launch__registers_per_thread` MUST stay <= 64 so the occupancy stays at 8 blocks/SM (32 warps/SM). Round 0 was 61; round 1's loop pushed it to 72 and cost 1.2%. If the new params push it above 64, add `__launch_bounds__(num_threads, 8)` and confirm `Local Memory Spilling Requests == 0`.
- Grid must be exactly `(max_chunks, num_kv_heads)` with `max_chunks = max_blocks / num_kv_heads` so total blocks ~= round 0's 1136 (1 wave). Do not launch a fixed 160/1024-chunk grid.
- Keep `launch_paged_attention`'s signature and the literal kernel name `paged_attention_kernel`.
- Everything else (compute_qk, update_local_state, sync_state, state_t, cp.async 2-stage pipeline, `wait_group<2*num_stages_smem-1>`, `PrefetchMode::kPrefetch`) unchanged.

## Pitfalls
- Correctness cases include batch 1 / len 1 and kv_heads 1, 2, 4: `max_chunks = max_blocks / num_kv_heads` must be >= 1 and the plan's C search must handle `pages_b` of 1 (clamp `pages_b = max(ceil(len/16), 1)`), and `chunk_end - chunk_start` must never be 0 (a zero-size chunk with `-inf` logits would still be fine, but avoid it by never creating more chunks than pages).
- Do not zero `tmp_s`/`tmp_v` for chunks that are not launched; every launched chunk writes its own partial.
- `o_indptr` must be the device array handed to the merge kernel; its `indptr[pos+1]-indptr[pos]` = number of chunks of sequence `pos`.
- The plan and main kernels are in the same stream: no extra sync needed, but do not read `n_chunks` on the host.
- If anything about the plan goes wrong, the symptom is `dram__bytes_read` growing (overlapping chunks) or wrong outputs for the batch-1/long cases.

## Expected result and check
Target ~2.530 ms (1.007x): same kernel, no D2H/H2D/sync per call. Verify `dram__bytes_read.sum ~ 2.23 GB`, DRAM >= 96.5%, registers <= 64, 8 blocks/SM, and the total time. Do NOT spend attempts on pipeline/stage changes this round.