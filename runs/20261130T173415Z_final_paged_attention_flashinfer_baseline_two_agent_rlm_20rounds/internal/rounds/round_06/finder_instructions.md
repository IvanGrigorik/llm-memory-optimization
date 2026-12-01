## Facts to respect (measured, all four profiles)
Every round reads the same irreducible `dram__bytes_read.sum = 2.2327 GB` (= the unique K+V footprint, 0% amplification) at 95.3-96.9% of ncu's sustained DRAM peak, and `dram__bytes_per_active_cycle` is already at peak, so the *kernel* is at the hardware roofline: DRAM clocks are identical in every profile (9.491 GHz) and the round-to-round spread of the kernel itself is +-0.7% (2.532 / 2.546 / 2.562 / 2.566 ms). The only non-noise item left is the work done OUTSIDE the main kernel: the harness total is kernel + 12.5-14.7 us, which is the second (merge) kernel launch + its execution + the main launch. So this round removes the merge kernel: one single kernel launch per call.

## Change: fuse the merge into the main kernel (cross-block completion counters)
Base round 4's file. Keep its body, its per-block warp plan (`plan_pages` / `plan_count_chunks` / `plan_chunk_size`), its chunk split, `bdx=16`, `bdy=GROUP_SIZE`, `bdz`, `NUM_STAGES_SMEM=2`, `tile_size_per_bdx`, 9232 B smem, the cp.async pipeline, `compute_qk`, `update_local_state`, `sync_state`, and the partial stores to `tmp_v`/`tmp_s`. Delete `PersistentVariableLengthMergeStatesKernel` and `VariableLengthMergeStates` entirely.

1) Grid = exactly one resident wave, without a register cap (round 5 added `__launch_bounds__` and the compiler then used 64 regs and the kernel got slower; round 0 had no cap and 61 regs and was the fastest of all rounds):
```
int nb = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kernel, Config::num_threads, Config::smem_size);
nb = min(nb, 8);                       // 8 blocks/SM is one exact wave on this GPU
max_blocks = nb * num_sm;              // 1136
max_chunks = max(1u, max_blocks / num_kv_heads);   // 142 for kv_heads 8
grid = dim3(max_chunks, num_kv_heads); // 1136 blocks, every SM gets exactly 8
```
Do NOT add `__launch_bounds__`. After the edit, `launch__registers_per_thread` must be <= 64 (round 4 used 55); if it exceeds 64 because of the new merge code, put the merge into a separate `__noinline__` device function called once after the main loop, and only if that fails use `__launch_bounds__(128, 8)`.

2) Counters: the int workspace gets `done[batch_size * num_kv_heads]` int32, zeroed every call with one `cudaMemsetAsync(done, 0, batch_size*num_kv_heads*sizeof(int32_t), stream)` issued between the workspace reserve and the main launch (no cross-launch state; the counters are re-zeroed on every call).

3) In the main kernel, after the partial store for this (chunk, kv head), and after a `__threadfence()`:
```
__shared__ int s_last;
if (tid == 0) {
  int old = atomicAdd(params.done + batch_idx * num_kv_heads + kv_head_idx, 1);
  s_last = (old == (int)n_chunks_of_seq - 1);   // n_chunks_of_seq from the plan, published in smem
}
__syncthreads();
if (!s_last) return;
__threadfence();                                 // acquire
```
4) The last block merges only its own kv head's group and writes the final output (this is the same math as the deleted merge kernel: `m = max(m,s); f1 = exp2(m_prev-m); f2 = exp2(s-m); d = d*f1+f2; o = o*f1+v*f2`, then `o/d`, with `d > 0 ? rcp : 0`):
```
const uint32_t item0 = base_b * num_kv_heads + kv_head_idx;   // first item of this sequence
for (uint32_t h = warp_id; h < bdy; h += num_warps) {          // one warp per q head, 32 lanes x 4 floats
  float4 acc = {0,0,0,0}; float m = -inf, d = 0;
  for (uint32_t i = 0; i < n_chunks_of_seq; ++i) {
    const uint32_t item = item0 + i * num_kv_heads;
    float s   = __ldcg(params.lse + item * num_qo_heads + kv_head_idx*bdy + h);
    float4 v  = __ldcg((const float4*)(params.o + (item * bdy + h) * HEAD_DIM) + lane);
    ... online-softmax update of acc, m, d ...
  }
  float r = (d > 0.f) ? __frcp_rn(d) : 0.f;
  ((float4*)(out + (batch_idx*num_qo_heads + kv_head_idx*bdy + h) * HEAD_DIM))[lane] = {acc.x*r, acc.y*r, acc.z*r, acc.w*r};
}
```
`lane = tid % 32`, `warp_id = tid / 32`, `num_warps = (bdx*bdy*bdz)/32`. `out` must be a new `float*` param on `Params` (the final output), while `params.o`/`params.lse` keep pointing at `tmp_v`/`tmp_s`. Publish `base_b` and `n_chunks_of_seq` in the 4-scalar shared publish that already exists (smem +8 B).

## Pitfalls
- Round 3 failed `racecheck` because one block read plan data another block had written through global memory. Nothing here may depend on another block's *plan*; only the partials are cross-block, and they are published with `__threadfence()` before the atomicAdd and read with `__ldcg` (L1 bypass) after the acquire fence. Keep that order exactly; do not drop either fence.
- Read the partials with `__ldcg` (not plain loads): L1 is not coherent across SMs.
- `if (!s_last) return;` must come after the `__syncthreads()` that publishes `s_last`, and it is block-uniform, so no later barrier may be skipped by part of the block.
- The counter index must be `batch_idx * num_kv_heads + kv_head_idx` (per sequence AND kv head, because the chunks of one sequence are spread over num_kv_heads blocks per chunk).
- Every launched block must increment exactly once, including blocks whose chunk is the sequence's only chunk. Do not increment before the partial store, and do not skip the store when `n_chunks_of_seq == 1`.
- Keep `bdy <= 32`; for GROUP_SIZE 16 (MQA case) `bdy = 16` and the merge loop iterates twice over 8 warps.
- Correctness cases include batch 1 / len 1 (n_chunks_of_seq == 1, the merge is a copy), kv_heads 1, 2, 4, and the 65536-token sequence (n_chunks_of_seq = 512): that one block merges 512 partials x 16 heads from L2, which is fine, but do not let its loop bound be a compile-time constant.

## Verify
One kernel launch per call. `launch__grid_size == 1136`, `launch__registers_per_thread <= 64`, `Local Memory Spilling Requests == 0`, `dram__bytes_read.sum == 2.2327 GB`, DRAM >= 96%, `paged_attention_kernel` `Duration <= 2.545 ms`, harness total < 2.547 ms (round 0). Run compute-sanitizer racecheck and memcheck before submitting.