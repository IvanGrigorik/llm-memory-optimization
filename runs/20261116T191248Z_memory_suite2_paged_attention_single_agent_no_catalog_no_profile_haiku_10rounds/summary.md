# Optimization result

Benchmark: memory_paged_attention
Status: complete
Reason: Completed all 10 optimization rounds
Mode: source_only
Estimated model cost: $0.1414

Best: round_06_8-way-split-k-over-pages+last-block-merge-via-atomic-counter+gqa-head-sharing-across-query-heads+streaming-cache-hints-for-k-v at 4.3615x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 11.25 | 1.0000x |
| 1 | round_01_gqa-head-sharing-across-query-heads+16-byte-vectorized-kv-loads+unroll-loads-for-memory-parallelism+warp-shuffle-and-shared-memory-merge | - | True | 2.651 | 3.9036x |
| 2 | round_02_3-blocks-per-sm-for-residency+streaming-cache-hints-for-k-v+2-page-unroll-to-limit-registers+gqa-head-sharing-across-query-heads | - | True | 2.828 | 3.7368x |
| 3 | round_03_streaming-cache-hints-for-k-v+4-page-unroll-for-memory-parallelism+gqa-head-sharing-across-query-heads | - | True | 2.646 | 4.0636x |
| 4 | round_04_8-page-unroll-for-more-bytes-in-flight+streaming-cache-hints-for-k-v+gqa-head-sharing-across-query-heads | - | True | 2.737 | 4.0791x |
| 5 | round_05_split-k-over-pages-with-interleaving+last-block-merge-via-atomic-counter+gqa-head-sharing-across-query-heads+streaming-cache-hints-for-k-v | - | True | 2.589 | 4.2352x |
| 6 | round_06_8-way-split-k-over-pages+last-block-merge-via-atomic-counter+gqa-head-sharing-across-query-heads+streaming-cache-hints-for-k-v | - | True | 2.596 | 4.3615x |
| 7 | round_07_16-way-split-k-over-pages+last-block-merge-via-atomic-counter+gqa-head-sharing-across-query-heads+streaming-cache-hints-for-k-v | - | True | 2.626 | 4.2605x |
| 8 | round_08_8-way-split-k-over-pages+8-page-unroll-for-bytes-in-flight+last-block-merge-via-atomic-counter+streaming-cache-hints-for-k-v | - | True | 2.631 | 4.3324x |
| 9 | round_09_8-way-split-k-over-pages+3-blocks-per-sm-for-residency+last-block-merge-via-atomic-counter+streaming-cache-hints-for-k-v | - | True | 4.624 | 2.4305x |
| 10 | round_10_8-way-split-k-over-pages+4-page-unroll-for-bytes-in-flight+last-block-merge-via-atomic-counter | - | True | 2.634 | 4.3247x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 16,
  "gpu_invocations": 441,
  "cost_usd": 0.14144430000000002,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 868.2990686810081,
  "input_tokens": 955263,
  "output_tokens": 91836,
  "reasoning_tokens": 33217,
  "reasoning_tokens_reported_responses": 16,
  "reasoning_tokens_missing_responses": 0
}
```
