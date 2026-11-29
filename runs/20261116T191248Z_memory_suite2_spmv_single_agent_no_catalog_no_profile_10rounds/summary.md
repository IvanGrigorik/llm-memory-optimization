# Optimization result

Benchmark: memory_spmv
Status: complete
Reason: Completed all 10 optimization rounds
Mode: source_only
Estimated model cost: $0.1954

Best: round_09_float4-aligned-blocks-for-short-rows+masked-blocks-no-extra-gathers+persisting-l2-window-over-x+hybrid-long-short-split at 1.9567x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 6.499 | 1.0000x |
| 1 | round_01_streaming-cache-hints-for-matrix-arrays+keep-x-l2-resident+unroll-8-sector-reuse | - | True | 6.909 | 0.8892x |
| 2 | round_02_hybrid-long-short-row-split+warp-per-row-for-long-rows+atomic-append-row-classification | - | True | 3.481 | 1.7704x |
| 3 | round_03_uniform-warp-per-row+coalesced-in-row-loads+shuffle-reduction+persistent-grid-stride | - | True | 4.312 | 1.4319x |
| 4 | round_04_warp-owns-32-rows-coalesced-span+per-lane-warp-binary-search-row-lookup+per-warp-shared-accumulation+single-write-per-row | - | True | 6.245 | 0.9843x |
| 5 | round_05_hybrid-long-short-split+x-gathers-with-l2-evict-last-policy+matrix-streamed-evict-first+warp-per-row-long-rows | - | True | 3.441 | 1.7922x |
| 6 | round_06_coalesced-span-per-warp+shuffle-redistribute-to-owner-lane+classify-long-rows-vs-short-runs+no-atomics-no-shared-memory | - | True | 4.42 | 1.3920x |
| 7 | round_07_cut-off-lowered-to-8+unroll-4-long-row-loop+thread-per-row-short-rows | - | True | 4.088 | 1.5115x |
| 8 | round_08_persisting-l2-window-over-x+per-launch-attribute-no-stream-mutation+hybrid-long-short-split+unroll-4-loads | - | True | 3.348 | 1.8485x |
| 9 | round_09_float4-aligned-blocks-for-short-rows+masked-blocks-no-extra-gathers+persisting-l2-window-over-x+hybrid-long-short-split | - | True | 3.146 | 1.9567x |
| 10 | round_10_16b-block-loads-in-long-kernel+persisting-window-clamped-to-l2-capacity+float4-masked-short-row-blocks+hybrid-long-short-split | - | True | 3.299 | 1.8656x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 16,
  "gpu_invocations": 453,
  "cost_usd": 0.195413862,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1805.5867660829972,
  "input_tokens": 1417389,
  "output_tokens": 192210,
  "reasoning_tokens": 164554,
  "reasoning_tokens_reported_responses": 16,
  "reasoning_tokens_missing_responses": 0
}
```
