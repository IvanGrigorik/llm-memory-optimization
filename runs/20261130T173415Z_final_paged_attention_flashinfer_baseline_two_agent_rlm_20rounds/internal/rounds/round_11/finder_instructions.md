## The number that matters
Measured over seven profiles, every kernel reads the same irreducible 2.2327 GB and sits at 96.4-97.0% of sustained DRAM peak, so all rounds are within +-0.5% of each other; the remaining spread is (i) how the last blocks drain and (ii) the ~15 us of per-call work outside the main kernel. Per-block work in the base round is 4364 tokens (124 chunks) vs round 0's 3810 (142 chunks), and the base round's kernel measures 2.5416 ms vs round 0's 2.5323 — the base round's blocks are 14% larger, so its longest block finishes later. This round keeps the lean merge and the correct math, and makes the blocks smaller and the plan cheaper.

## Change 1: 2-stage pipeline, 9 blocks/SM, finer chunks (159 per sequence set)
In the base round's `BatchDecodeKernelConfig`:
- `NUM_STAGES_SMEM = 3` -> `2` (the two `wait_group<2 * num_stages_smem - 1>()` become `wait_group<3>` automatically; the prologue issues 2 K groups + 2 V groups = 4).
- `kv_offset_smem` becomes `uint32_t*` instead of `size_t*` (all KV offsets are < 4 GB: 2.5 GB cache), so `smem_extra` is 512 B instead of 1024 B and the dynamic smem is `9216 + 512 + 16 = 9744 B`. With the 1 KB driver reserve that is 9 blocks/SM (10768 x 9 < 102400), so the cached occupancy query returns 9 and `max_blocks = 9*142 = 1278`, `max_chunks = 1278/num_kv_heads = 159` for kv_heads 8, grid `dim3(159, 8)` = 1272 blocks = 1.28 waves at 9 blocks/SM. Verify `Block Limit Shared Mem == 9`, `launch__grid_size == 1272`, `launch__blocks_per_sm == 9`, 18 in-flight stage-slots/SM.
- Keep everything else in the hot loop identical: `bdx=16`, `bdy=GROUP_SIZE`, `bdz`, `tile_size_per_bdx`, `PrefetchMode::kPrefetch`, `compute_qk`, `update_local_state`, `sync_state`, the partial stores, and the `n_b == 1` direct-`out` fast path.

## Change 2: per-warp plan, no shared publish, no barrier before the prologue
Today every block runs the plan in warp 0 and publishes 4-6 ints through shared memory, and the whole block waits at a `__syncthreads()` before it can issue its first cp.async. The plan helpers (`plan_pages`, `plan_count_chunks`, `plan_chunk_size`) are already warp-uniform, so make EVERY warp compute the plan itself and keep the results in registers:
```
// in every warp, no shared memory, no barrier
const uint32_t C = plan_chunk_size(seq_lens, batch_size, max_chunks, params.max_pages_per_seq, lane);
uint32_t base = 0, my_base = 0, my_pages = 0, my_len = 0, my_nb = 0, n_chunks = 0;
for (uint32_t b = 0; b < batch_size; ++b) {            // <= 64 iterations, same in every warp
  const uint32_t len_b = (uint32_t)seq_lens[b];
  const uint32_t pages_b = constexpr_max(ceil_div(len_b, PA_PAGE_SIZE), 1U);
  const uint32_t n_b = ceil_div(pages_b, C);
  if (bx >= base && bx < base + n_b) { my_base = bx - base; my_pages = pages_b; my_len = len_b; my_nb = n_b; }
  base += n_b;
}
n_chunks = base;
if (bx >= n_chunks) return;                            // warp-uniform, whole block agrees
const uint32_t sp = my_base * my_pages / my_nb, ep = (my_base + 1) * my_pages / my_nb;
const uint32_t chunk_start = sp * PA_PAGE_SIZE;
const uint32_t chunk_size  = min(ep * PA_PAGE_SIZE, my_len) - chunk_start;
```
All four warps compute the same integers, so no barrier and no shared slot is needed; delete the shared publish and lower `smem_size` accordingly (this is what makes the 9744 B figure exact). Hoist nothing from this loop into the hot loop: it runs once, before the prologue.
The merge kernel must keep using the same helpers with the same `C` and the same balanced split (it already computes them itself), and must map an item to `(base_of_sequence + c) * num_kv_heads + kv_head` exactly as it does now.

## Keep
`launch_paged_attention`'s signature, the literal kernel name `paged_attention_kernel`, the lean register-only merge kernel from the base round (`__ldcg`, warp per query head, V by group-local head, S by global head, `n_b == 0` zeros / `n_b == 1` no-op), the two-launch path, and the cached occupancy (no `__launch_bounds__`, `cudaFuncSetAttribute` before the occupancy query).

## Verify and report
`launch__grid_size == 1272`, `launch__blocks_per_sm == 9`, `launch__registers_per_thread <= 56`, `Local Memory Spilling Requests == 0`, `dram__bytes_read.sum == 2.2327 GB` (a growth means the chunk split or the plan diverged between the two kernels), `dram__cycles_active.avg.pct_of_peak_sustained_elapsed >= 96.3%`, main-kernel `Duration <= 2.5456 ms` (the best non-baseline kernel so far), and the harness total. Run memcheck and racecheck before submitting.

## Pitfalls
- `uint32` offsets: keep the multiplication order so nothing overflows 32 bits (`page * stride_page + ...` must stay under 4.29e9; the cache is 2.5 GB, so `size_t` arithmetic is still needed for the byte pointer add — cast the uint32 offset to `size_t` when adding it to the pointer).
- Do not remove the uniform early return or move it after the first `__syncthreads()` of the prologue.
- Do not touch the merge kernel's indexing: V by group-local head, S by global head (round 6 and round 10 both failed on this).
- Do not add fences, atomics or a `cudaMemsetAsync`; round 9 measured -2.4% for that.
- `plan_chunk_size` must be called with a warp-uniform `tid` (pass `lane`, not `tid`) so all lanes agree.