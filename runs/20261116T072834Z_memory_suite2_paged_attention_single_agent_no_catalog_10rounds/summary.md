# Optimization result

Benchmark: memory_paged_attention
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.2247

Best: round_09_block-uniform-early-out-for-idle-blocks+sector-aligned-partials+single-pass-online-combine+two-splits-merged-in-shared-memory at 4.1443x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 11.66 | 1.0000x |
| 1 | round_01_split-kv-flash-decoding+warp-per-head-barrier-free+vectorized-16-byte-k-v-loads+gqa-group-k-v-reuse-in-block | - | True | 2.658 | 3.8991x |
| 2 | round_02_split-kv-flash-decoding+8-warp-blocks-for-wider-contiguous-reads+vectorized-16-byte-k-v-loads+gqa-group-k-v-reuse-in-block | - | True | 2.659 | 3.8830x |
| 3 | round_03_half-the-split-bookkeeping+split-kv-flash-decoding+warp-per-head-barrier-free+vectorized-16-byte-k-v-loads | - | True | 2.673 | 3.9058x |
| 4 | round_04_two-splits-merged-in-shared-memory+half-the-partial-write-read-traffic+split-kv-flash-decoding+vectorized-16-byte-k-v-loads | - | True | 2.615 | 3.9485x |
| 5 | round_05_four-splits-merged-in-shared-memory+quarter-the-partial-traffic+split-kv-flash-decoding+vectorized-16-byte-k-v-loads | - | True | 2.623 | 4.0095x |
| 6 | round_06_32-bit-addressing-in-the-hot-loop+two-splits-merged-in-shared-memory+split-kv-flash-decoding+vectorized-16-byte-k-v-loads | - | True | 2.614 | 4.0640x |
| 7 | round_07_sector-aligned-partials+single-pass-online-combine+two-splits-merged-in-shared-memory+split-kv-flash-decoding | - | True | 2.61 | 4.0369x |
| 8 | round_08_448-token-chunks-for-finer-balance+sector-aligned-partials+single-pass-online-combine+two-splits-merged-in-shared-memory | - | True | 2.645 | 3.9387x |
| 9 | round_09_block-uniform-early-out-for-idle-blocks+sector-aligned-partials+single-pass-online-combine+two-splits-merged-in-shared-memory | - | True | 2.611 | 4.1443x |
| 10 | round_10_two-pairs-per-combine-block+block-uniform-early-out-for-idle-blocks+two-splits-merged-in-shared-memory+split-kv-flash-decoding | - | True | 2.611 | 4.0553x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 15,
  "gpu_invocations": 464,
  "cost_usd": 0.22472615199999996,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1831.4190017729998,
  "input_tokens": 1728503,
  "output_tokens": 188207,
  "reasoning_tokens": 133373,
  "reasoning_tokens_reported_responses": 15,
  "reasoning_tokens_missing_responses": 0
}
```
