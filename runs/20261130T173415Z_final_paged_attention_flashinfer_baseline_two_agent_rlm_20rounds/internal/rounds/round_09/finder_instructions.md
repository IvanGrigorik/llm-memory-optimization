## What the six profiles prove (read this first; do not re-derive)
All rounds read the same irreducible `dram__bytes_read.sum = 2.2327 GB` — the unique K+V footprint with only the unavoidable last-page rounding (0.7%) — at 15.45 sectors per warp request (perfect coalescing), and `dram__cycles_active` is 95.3-97.0% of peak on every DRAM instance. The kernel is at the memory roofline; DRAM clocks are identical (9.491 GHz) in every profile. Kernel durations: r0 2.5323, r4 2.5456, r8 2.5464, r5 2.5665, r7 2.5666, r6 2.5772 ms, i.e. everything since r0 is within the harness's own repeat spread (r0's own min/max totals were 2.5459/2.5671). What is NOT noise is the gap between the harness total and the kernel: 9-23 us per call, which is the second launch plus the merge kernel. Round 8 (2.563 ms, the best modified round; kernel 2.5464, 3-stage pipeline, 21 in-flight slots/SM) still pays it. This round removes it: ONE kernel launch per call, no separate merge kernel.

## Base: round 8, unchanged except the merge
Keep r8's file exactly: `NUM_STAGES_SMEM = 3`, `bdx=16`, `bdy=GROUP_SIZE`, `bdz`, `tile_size_per_bdx`, cached occupancy (no clamp, no `__launch_bounds__`, `cudaFuncSetAttribute` before the occupancy query), `max_blocks = 7*142 = 994`, `max_chunks = max_blocks/num_kv_heads = 124`, grid `dim3(124, 8)` = 992 blocks, the per-block warp plan (`plan_pages`/`plan_count_chunks`/`plan_chunk_size`), the balanced `sp = (bx-base)*pages_b/n_b` split, the 4-scalar shared publish + uniform `if (bx >= n_chunks) return;`, the cp.async pipeline, `compute_qk`, `update_local_state`, `sync_state`, and the partial stores `tmp_v[(item*bdy + ty)*head_dim + tx*vec_size]`, `tmp_s[item*num_qo_heads + qo_head_idx]` with `item = bx*num_kv_heads + by`.

## Change: publish partials, then let the last block of each (sequence, kv head) merge them
1. `Params` gains `float* out_final` (the driver's `out`); `params.o`/`params.lse` keep pointing at `tmp_v`/`tmp_s`. Also extend the per-block plan publish to keep `base_b` (the first chunk index of this sequence) and `n_b` (its chunk count) — both are already computed inside the `if (tid == 0)` loop, so just store them in the existing shared array (grow it from 4 to 6 ints = +8 B, smem 13312 -> 13320, still 7 blocks/SM).
2. Host: allocate `done[batch_size * num_kv_heads]` int32 in the int scratch and zero it every call with one `cudaMemsetAsync(done, 0, batch_size*num_kv_heads*4, stream)` issued between the reserve and the launch. Delete `PersistentVariableLengthMergeStatesKernel`, `VariableLengthMergeStates`, and their launch. Timed path = memset + ONE `paged_attention_kernel` launch.
3. At the end of the main kernel, after this block's partial store, `__threadfence()`, then:
```
__shared__ int s_last;
if (tid == 0) s_last = (atomicAdd(params.done + batch_idx*num_kv_heads + kv_head_idx, 1) == (int)n_b - 1);
__syncthreads();
if (!s_last) return;
__threadfence();     // acquire
```
4. The last block merges only its own group (heads `kv_head_idx*bdy + h`, `h < bdy`) and writes FP32 `out`:
```
for (uint32_t h = warp_id; h < bdy; h += num_warps) {          // warp per head, 32 lanes x 4 floats
  float4 acc = {0,0,0,0}; float m = -inf, d = 0.f;
  for (uint32_t c = 0; c < n_b; ++c) {
    const uint32_t item = (base_b + c) * num_kv_heads + kv_head_idx;
    const float s = __ldcg(params.lse + item*num_qo_heads + kv_head_idx*bdy + h);
    const float4 v = __ldcg(reinterpret_cast<const float4*>(params.o + (item*bdy + h)*HEAD_DIM) + lane);
    const float mn = fmaxf(m, s);
    const float f1 = math::ptx_exp2(m - mn), f2 = math::ptx_exp2(s - mn);
    d = d*f1 + f2; acc.x = acc.x*f1 + v.x*f2; acc.y = acc.y*f1 + v.y*f2;
    acc.z = acc.z*f1 + v.z*f2; acc.w = acc.w*f1 + v.w*f2; m = mn;
  }
  const float r = (d > 0.f) ? __frcp_rn(d) : 0.f;
  float4* dst = reinterpret_cast<float4*>(params.out_final + (batch_idx*num_qo_heads + kv_head_idx*bdy + h)*HEAD_DIM) + lane;
  *dst = make_float4(acc.x*r, acc.y*r, acc.z*r, acc.w*r);
}
```
`lane = tid % 32`, `warp_id = tid / 32`, `num_warps = bdx*bdy*bdz/32` (=4 here). Put this merge in a `__noinline__ __device__` function so the hot loop's register count does not grow: after the edit `launch__registers_per_thread` must stay <= 56 and `Local Memory Spilling Requests == 0`.
5. Optional but recommended, same edit: if `n_b == 1` the block skips the partial store entirely, normalizes its own state (`st.normalize()`, then store to `out_final` for its group) and returns without touching `done` — no other block of that (sequence, kv head) exists, so no merge is needed. This removes the partial round trip for short sequences and for the batch-1/len-1 correctness cases.

## Pitfalls (each of these already cost a submission)
- V is indexed by the GROUP-LOCAL head (`(item*bdy + h)`), S by the GLOBAL head (`item*num_qo_heads + kv_head_idx*bdy + h`). Round 6's first attempt used the global head for both and only kv head 0 was right.
- Read the partials with `__ldcg` (L1 is not coherent across SMs), keep `__threadfence()` BEFORE the atomicAdd and a second one after observing completion, and keep `if (!s_last) return;` after the publishing `__syncthreads()` (block-uniform).
- The counter index is `batch_idx*num_kv_heads + kv_head_idx`; every launched block must increment exactly once, and never before its partial store.
- No global plan state: round 3 failed `racecheck` when a block read plan data written by another block. Only the partials cross blocks here.
- Keep the uniform `if (bx >= n_chunks) return;` before any of the above.
- GROUP_SIZE 16 (MQA case) gives `bdy = 16` and 8 warps, so the merge loop must iterate (it does, via `h += num_warps`).

## Verify
One `paged_attention_kernel` launch (plus one memset). `launch__grid_size == 992`, `launch__registers_per_thread <= 56`, no spill, `dram__bytes_read.sum == 2.2327 GB`, `dram__cycles_active >= 96.4%`, kernel `Duration <= 2.547 ms`, harness total < 2.563 ms (round 8) and, if the kernel lands at round 0's 2.532, < 2.547 ms (round 0). Run compute-sanitizer memcheck AND racecheck before submitting.