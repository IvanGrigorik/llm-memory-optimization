## Where we are (measured; do not re-derive)
Round 0 = 2.547 ms total, of which the main kernel is 2.53 ms. The main kernel already reads `dram__bytes_read.sum = 2.2327 GB`, exactly the unique K+V footprint (0% amplification), with 15.45 sectors per warp request and `dram__cycles_active = 96.96%` on every DRAM instance: it is at the hardware roofline (the remaining 3% is refresh, not recoverable). Round 3 (2.582 ms) kept round 0's body verbatim: registers 61, 8 blocks/SM, grid 1136, `dram__bytes_read = 2.2328 GB`, DRAM 95.6% — the kernel is the same; the round-to-round spread of the harness is ±0.4%, so only the non-kernel work is left to remove. Round 3 still launches THREE kernels per call: `paged_attention_plan_kernel<<<1,256>>>` (a single block on a single SM doing a serial binary search over the batch: pure dead time, ~5 us), the main kernel, and the merge kernel. This round deletes the plan kernel and its int scratch buffer entirely: every block computes the plan it needs, locally, from `seq_lens`.

## Change: fold the plan into the kernels (no plan kernel, no int scratch, no global plan state)
Write one `__device__ __forceinline__` helper used by BOTH the main and the merge kernel, e.g.

```
// deterministic, identical in every block; nothing is written to global memory
// batch <= 1024 assumed (assert / clamp). s_* are per-block shared arrays.
__device__ void compute_plan(const int32_t* seq_lens, uint32_t batch, uint32_t max_chunks,
                             uint32_t page_size, uint32_t* s_pages, uint32_t* s_base,
                             uint32_t* s_nchunks, uint32_t tx, uint32_t nthreads);
```
Steps, in this order, with `__syncthreads()` between phases (use the block's full thread count):
1. `s_pages[b] = max(ceil_div((uint32_t)seq_lens[b], page_size), 1)` for `b = tx; b < batch; b += nthreads` (this is one division per thread per iteration).
2. block reduction of `sum s_pages` (shared-memory tree over the block, or `__reduce_add_sync` per warp + one shared slot per warp); thread 0 computes `C = max(8U, ceil_div(total, max_chunks))`.
3. Loop `while (n > max_chunks)`: every thread recomputes its own `ceil_div(pages_b, C)` and the block reduces again; thread 0 then does `C += max(1U, C >> 4)`. At most ~16 iterations; if it still does not fit, set `C = max_pages_per_seq`. Publish `C` in shared memory and `__syncthreads()`.
4. `s_nb[b] = ceil_div(s_pages[b], C)`; thread 0 does the exclusive prefix sum into `s_base[batch+1]` and writes `s_nchunks = s_base[batch]`.
`max_chunks` = `max_blocks / num_kv_heads` (same value the host already caches), `page_size = PA_PAGE_SIZE`, and the chunk split stays the balanced one round 3 already uses: for chunk `j` of sequence `b`, `sp = j*s_pages[b]/s_nb[b]`, `ep = (j+1)*s_pages[b]/s_nb[b]`, `chunk_start = sp*page_size`, `chunk_end = min(ep*page_size, (uint32_t)seq_lens[b])`.

Main kernel: call the helper with a small shared area (`s_pages[1024]`, `s_base[1025]`, `s_nchunks` = 8 KB+ of *static* shared memory — that would cut occupancy, so instead compute the scan WITHOUT materializing the arrays: thread 0 loops `b = 0..batch-1` accumulating `base` and `nb`, and when `base <= bx < base+nb` it records `batch_idx = b`, `sp`, `ep` for this block; publish those three ints plus `n_chunks` in 4 shared ints, then `__syncthreads()`, then `if (bx >= n_chunks) return;`). Add 16 B to `Config::smem_size` for those 4 ints. Everything else in the main kernel stays exactly round 3's body (`bdx=16`, `bdy=GROUP_SIZE`, `bdz`, 2 cp.async stages, `compute_qk`, `update_local_state`, `sync_state`, the partial stores into `tmp_v`/`tmp_s` at `(bx*num_kv_heads + kv_head)*bdy + ty` / `(bx*num_kv_heads + kv_head)*num_qo_heads + qo_head_idx`).

Merge kernel: give it `seq_lens` + `max_chunks` instead of `indptr`, call the same helper (it may materialize `s_base[batch+1]` in shared: its dynamic smem is ~4.6 KB and batch <= 64 in the timed case, but size the shared array by the dynamic smem budget, e.g. `(batch+1)` ints added to `smem_size`). `num_index_sets = s_base[pos+1] - s_base[pos]`, `indptr[pos] -> s_base[pos]`. Keep its `head_idx / group` and `num_kv*num_heads` / `num_heads*head_dim` strides exactly as they are.

Host path per call, nothing else: `reserve` the float scratch for `max_chunks*num_kv_heads*GROUP_SIZE*HEAD_DIM` + `max_chunks*num_kv_heads*num_qo_heads` floats (keep the cached `max_blocks` static), launch the main kernel `<<<dim3(max_chunks, num_kv_heads), dim3(bdx,bdy,bdz), smem_size>>>`, launch the merge kernel. Delete `paged_attention_plan_kernel`, `PagedAttentionPlanScratchInts`, the int workspace reservation and the `int_d` pointers. `launch_paged_attention`'s signature and the literal name `paged_attention_kernel` stay.

## Pitfalls (one already cost us a round)
- Racecheck FAILED in round 3 when the plan was computed by a block reduction and its result was read back from GLOBAL memory by other blocks. That is why nothing may go through global memory now: the plan is recomputed per block in shared memory, with `__syncthreads()` after every phase, and no block reads another block's plan data.
- The chunk table must be identical in the main and the merge kernel (same `C`, same balanced split, same rounding), otherwise the merge reads the wrong partials. Use the same helper, not two copies.
- Do not add static shared arrays sized by `batch` to the main kernel (it has 9.2 KB dynamic + 1 KB driver and must keep 8 blocks/SM). Use the scalar scan above.
- `if (bx >= n_chunks) return;` must come AFTER the `__syncthreads()` that publishes the plan and must be uniform for the whole block.
- Keep `launch__registers_per_thread <= 64` and `Local Memory Spilling Requests == 0`; the plan helper runs once per block before the hot loop, so hoist nothing from it into the loop.

## Verify
Two launches per call (check with nsys or by counting `Duration`), `dram__bytes_read.sum ~ 2.2328 GB` unchanged, DRAM >= 95.5%, registers <= 64, 8 blocks/SM, and the same outputs. Expected gain: the ~5 us serial plan kernel plus one launch — small, so also confirm nothing else regressed (same `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum` ~ 70.0 M).