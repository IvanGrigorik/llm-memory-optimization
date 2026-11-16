# Optimization result

Benchmark: memory_spmv
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1532

Best: round_08_persistent-blocks-with-tile-prefetch+nonzero-balanced-tiling+warp-shuffle-row-search+barrier-free-row-loop at 2.0486x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 6.511 | 1.0000x |
| 1 | round_01_nonzero-balanced-tiling+shared-memory-product-staging+coalesced-striped-loads+streaming-cache-hints-for-matrix-data | - | True | 3.105 | 1.9709x |
| 2 | round_02_warp-shuffle-row-search-without-barriers+issue-matrix-loads-before-search+nonzero-balanced-tiling+streaming-cache-hints-for-matrix-data | - | True | 3.003 | 2.0423x |
| 3 | round_03_block-prefix-sum-segment-reduction+vectorized-streaming-matrix-loads+barrier-free-row-piece-accumulation+nonzero-balanced-tiling | - | True | 3.489 | 1.7609x |
| 4 | round_04_barrier-free-row-piece-loop+coalesced-striped-loads+shared-memory-product-staging+nonzero-balanced-tiling | - | True | 3.011 | 2.0371x |
| 5 | round_05_transposed-double-prefix-sum-staging+block-prefix-sum-segment-reduction+vectorized-streaming-matrix-loads+barrier-free-row-piece-loop | - | True | 3.477 | 1.7633x |
| 6 | round_06_bounded-per-thread-piece-sums+warp-cooperative-long-piece-reduce+coalesced-striped-loads+barrier-free-row-loop | - | True | 3.069 | 1.9948x |
| 7 | round_07_more-loads-in-flight-per-thread+nonzero-balanced-tiling+coalesced-striped-loads+barrier-free-row-loop | - | True | 3.04 | 2.0190x |
| 8 | round_08_persistent-blocks-with-tile-prefetch+nonzero-balanced-tiling+warp-shuffle-row-search+barrier-free-row-loop | - | True | 2.997 | 2.0486x |
| 9 | round_09_persistent-blocks-with-tile-prefetch+bounded-per-thread-piece-sums+warp-cooperative-long-piece-reduce+warp-shuffle-row-search | - | True | 3.458 | 1.7786x |
| 10 | round_10_persistent-blocks-with-tile-prefetch+more-loads-in-flight-per-thread+warp-shuffle-row-search+barrier-free-row-loop | - | True | 3.507 | 1.7486x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 13,
  "gpu_invocations": 452,
  "cost_usd": 0.15317540000000004,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 721.7998425280093,
  "input_tokens": 1039194,
  "output_tokens": 98512,
  "reasoning_tokens": 67833,
  "reasoning_tokens_reported_responses": 13,
  "reasoning_tokens_missing_responses": 0
}
```
