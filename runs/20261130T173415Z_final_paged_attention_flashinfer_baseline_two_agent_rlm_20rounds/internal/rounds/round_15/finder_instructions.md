## Status: the main kernel is at the DRAM roofline; only the second launch is left
Round 14 (your base, 2.542 ms total, 1.002x) has main kernel `Duration` 2.5336 ms with `dram__cycles_active` 96.91% and `dram__bytes_read.sum` 2.2327 GB = the exact unique K+V footprint at 15.5 sectors/request (perfect). Round 0's kernel is 2.5323 ms — a 0.05% difference, i.e. noise. The remaining gap between our total and the kernel is 8.4 us, and it is entirely the second (merge) kernel: launch + a *serialized* latency chain. In round 14 the merge kernel is launched with `batch*num_kv_heads` = 512 blocks x 256 threads, and each warp walks the query heads of its kv head one after another, with a dependent `__ldcg` chain over the `n_b` partials inside each head: 8 heads x 4 dependent loads ~= 8 x 4 x ~600 cycles ~= 19 K cycles ~= 7 us of pure latency. That is the whole remaining overhead.

## The change: one warp per (batch, kv head, query head) task, loads unrolled
Keep the main kernel BYTE-IDENTICAL to round 14. Do not touch `NUM_STAGES_SMEM = 2`, the uint32 page offsets, `kPA_CHUNK_TOKENS = 4096`, the grid `dim3(chunks_per_seq, num_kv_heads, batch)`, the uniform early return, the `n_b == 1` direct-`out` path, the block shape, or the math. Rewrite ONLY the merge kernel's mapping:

- Tasks: one warp per (batch, kv head, query head) = `batch_size * num_qo_heads` warps (2048 for the timed case). Host launch: `nblks = ceil_div(batch_size * num_qo_heads, warps_per_block)` with `warps_per_block = 8` (256 threads) -> 256 blocks; `dim3(256)`.
- Kernel mapping:
```
const uint32_t gwarp = blockIdx.x * warps_per_block + (threadIdx.x >> 5);
const uint32_t lane  = threadIdx.x & 31;
if (gwarp >= batch_size * num_qo_heads) return;
const uint32_t pos  = gwarp / num_qo_heads;         // sequence
const uint32_t h    = gwarp - pos * num_qo_heads;   // global query head
const uint32_t kv   = h / group;                    // kv head of that query head
const uint32_t w    = h - kv * group;               // group-local head
const uint32_t len  = (uint32_t)seq_lens[pos];
const uint32_t n_b  = ceil_div(len, kPA_CHUNK_TOKENS);   // same formula the main kernel uses
```
- Load loop: the partial of chunk `c` lives at `item = (pos * chunks_per_seq + c) * num_kv_heads + kv`, i.e. `S + item*num_qo_heads + h` and `V + (item*group + w)*HEAD_DIM + lane*4`. Unroll by 4 so the loads overlap instead of serializing:
```
float4 acc = {0,0,0,0}; float m = -inf, d = 0.f;
uint32_t c = 0;
for (; c + 4 <= n_b; c += 4) {
  float s4[4]; float4 v4[4];
  #pragma unroll
  for (int u = 0; u < 4; ++u) {
    const uint32_t item = (pos * chunks_per_seq + c + u) * num_kv_heads + kv;
    s4[u] = __ldcg(S + item * num_qo_heads + h);
    v4[u] = __ldcg(reinterpret_cast<const float4*>(V + (item * group + w) * HEAD_DIM) + lane);
  }
  #pragma unroll
  for (int u = 0; u < 4; ++u) {
    const float mn = fmaxf(m, s4[u]), f1 = math::ptx_exp2(m - mn), f2 = math::ptx_exp2(s4[u] - mn);
    d = d*f1 + f2; acc.x = acc.x*f1 + v4[u].x*f2; acc.y = acc.y*f1 + v4[u].y*f2;
    acc.z = acc.z*f1 + v4[u].z*f2; acc.w = acc.w*f1 + v4[u].w*f2; m = mn;
  }
}
for (; c < n_b; ++c) { /* same body, one chunk */ }
const float r = (d > 0.f) ? __frcp_rn(d) : 0.f;
reinterpret_cast<float4*>(out + (pos * num_qo_heads + h) * HEAD_DIM)[lane] =
    make_float4(acc.x*r, acc.y*r, acc.z*r, acc.w*r);
```
- Keep the `n_b == 0` (write zeros, `s_merged` is null) and `n_b == 1` (copy `V` to `out` as float4) fast paths; both are now single-warp paths. Keep `__ldcg` (L1 is not coherent across SMs) and keep V indexed by the GROUP-LOCAL head `w`, S by the GLOBAL head `h` (rounds 6 and 10 both failed exactly there).
- Keep two launches per call, no `__launch_bounds__`, no atomics/fences/memset, no plan: `n_b`, `chunks_per_seq` and `group` are all derived from the shapes and `seq_lens[pos]`.

## Verify and report
- Main kernel: `Duration` must stay within 2.532-2.535 ms (identical code, so any change means it was edited), `launch__grid_size == 2048`, `dram__bytes_read.sum == 2.2327 GB`, `dram__cycles_active >= 96.8%`.
- Merge kernel: `launch__grid_size == 256`, `launch__block_size == 256`, no shared memory, registers <= 40.
- Report the harness total vs round 14's 2.542 ms, and the total-minus-kernel gap vs round 14's 8.4 us. If the gap does not shrink, say so and leave the code as is.

## Pitfalls
- `n_b` must use exactly `ceil_div(len, kPA_CHUNK_TOKENS)` with the same constant as the main kernel, or the merge reads the wrong partials (round 13's `chunks_per_seq` is a *host* bound, not the per-sequence count).
- Every block must handle `gwarp >= batch*num_qo_heads` by returning before any load.
- Do not add a `__syncthreads()`; there is no shared memory and no barrier in this kernel.
- GROUP_SIZE 1/2/4/16 cases exist: `group` comes from `num_qo_heads / num_kv_heads`, so `w = h % group` and `kv = h / group` must be computed from the same `group`.