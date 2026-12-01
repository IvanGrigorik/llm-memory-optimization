## Where the time actually goes (six profiles, all consistent)
The main kernel reads the irreducible `dram__bytes_read.sum = 2.2327 GB` (unique K+V footprint; the only excess is last-page rounding, 0.7%) at 15.45 sectors/request and 95-97% of sustained DRAM peak, so it is at the hardware roofline: r0 2.5323 ms, r4 2.5456, r8 2.5464 — a spread of 0.5% that is harness repeat noise (r0's own min/max totals were 2.5459/2.5671). Round 9's fused-merge single launch cost 2.4% (2.6065 ms kernel, DRAM 94.0%): the fences/atomics/`__ldcg` epilogue with 48 registers and `mio_throttle` 11.1 stalled the blocks that also feed the read stream. Do not repeat that.
What is left is the ~15 us of per-call work outside the main kernel: the second (merge) launch. Round 8's merge kernel is oversized for its job: for the timed case it launches 2048 blocks x 64 threads, each with a 2-stage cp.async pipeline, shared-memory staging and `__syncthreads`, to combine only `n_b ~ 2` partials of 512 B. This round keeps round 8's main kernel byte-identical and makes the merge trivial.

## Base: round 8, main kernel untouched
Keep everything in round 8 exactly as it is: `NUM_STAGES_SMEM = 3`, `bdx=16`, `bdy=GROUP_SIZE`, `bdz`, `tile_size_per_bdx`, the cached occupancy (`cudaFuncSetAttribute` before the occupancy query), `max_blocks = 994`, `max_chunks = 124`, grid `dim3(124, 8)` = 992, the per-block warp plan helpers, the balanced `sp = (bx-base)*pages_b/n_b` split, the 4-scalar publish + uniform early return, the cp.async pipeline, `compute_qk`, `update_local_state`, `sync_state`, and the partial stores to `tmp_v`/`tmp_s`. Do not change one instruction inside the hot loop, and do not add fences, atomics or counters anywhere (round 9 measured the cost of that).

## Change 1: replace the merge kernel with a register-only reduction
Delete `PersistentVariableLengthMergeStatesKernel` and write a new one (keep a kernel name distinct from `paged_attention_kernel`), still called from `VariableLengthMergeStates` so the host path stays two launches:
- grid = `batch_size * num_kv_heads` blocks (512 for the timed case), block = `32 * GROUP_SIZE` threads capped at 256 (`GROUP_SIZE=8` -> 256 threads = 8 warps; `GROUP_SIZE=16` -> 256 threads, loop `h` twice; `GROUP_SIZE<=4` -> mask off idle warps).
- Warp `w` of the block owns query head `h = kv_head_idx*GROUP_SIZE + w` (`w < GROUP_SIZE`), lane `l` owns dims `4l .. 4l+3`.
- No shared memory, no `__syncthreads`, no cp.async: read the partials straight into registers with `__ldcg` (L1 is not coherent across SMs):
```
float4 acc = {0,0,0,0}; float m = -inf, d = 0.f;
for (uint32_t c = 0; c < n_b; ++c) {                       // n_b from the same plan helper
  const uint32_t item = (base_b + c) * num_kv_heads + kv_head_idx;
  const float s = __ldcg(S + item*num_qo_heads + h);        // S indexed by the GLOBAL head
  const float4 v = __ldcg((const float4*)(V + (item*GROUP_SIZE + w)*HEAD_DIM) + l);  // V by GROUP-LOCAL head
  const float mn = fmaxf(m, s), f1 = math::ptx_exp2(m - mn), f2 = math::ptx_exp2(s - mn);
  d = d*f1 + f2; acc.x = acc.x*f1 + v.x*f2; acc.y = acc.y*f1 + v.y*f2;
  acc.z = acc.z*f1 + v.z*f2; acc.w = acc.w*f1 + v.w*f2; m = mn;
}
const float r = (d > 0.f) ? __frcp_rn(d) : 0.f;
((float4*)(out + (pos*num_qo_heads + h)*HEAD_DIM))[l] = make_float4(acc.x*r, acc.y*r, acc.z*r, acc.w*r);
```
- Keep the two existing fast paths: `n_b == 0` -> zeros (and `-inf` lse if `s_merged != nullptr`, which it is not here); `n_b == 1` -> copy `V` to `out` in FP32 without touching `S`.
- The plan (`base_b`, `n_b` per sequence) comes from the same warp-synchronous helpers the main kernel uses; one warp per block computes it into a `(batch+1)`-entry shared array (a few hundred bytes), then `__syncthreads()` once. If that shared array is what forces a large dynamic smem, compute `base_b`/`n_b` per warp instead with the existing helpers and no shared memory at all (preferred).

## Change 2 (small, in the main kernel's epilogue only): no partial round trip for single-chunk sequences
When `n_b == 1`, the block is the only writer for its (sequence, kv head): skip the `tmp_v`/`tmp_s` store, call `st.normalize()` and write `out` directly at `(batch_idx*num_qo_heads + qo_head_idx)*HEAD_DIM + tx*vec_size` (guard `tz == 0` as the current store does). Every other case keeps the current partial store. This touches only the epilogue after `sync_state`, so the hot loop and its register count are unchanged.

## Verify
`launch__registers_per_thread <= 56`, no spill, `dram__bytes_read.sum == 2.2327 GB`, `dram__cycles_active >= 96.3%`, main-kernel `Duration <= 2.547 ms`, and the harness total below round 8's 2.563 ms. If the total does not improve, report the total-minus-kernel gap explicitly instead of changing the main kernel.

## Pitfalls
- V is indexed by the GROUP-LOCAL head, S by the GLOBAL head; round 6's first attempt mixed them up and only kv head 0 was correct.
- `__ldcg` is required for the partials; plain loads can read a stale L1 line.
- Do not add `__threadfence`, atomics, `cudaMemsetAsync`, or any cross-block counter (round 9: -2.4%).
- The merge must stay a separate launch so the main kernel's occupancy and register count are untouched.
- GROUP_SIZE 1/2/4 correctness cases exist: mask warps with `w >= GROUP_SIZE` and keep the `n_b == 0/1` paths.