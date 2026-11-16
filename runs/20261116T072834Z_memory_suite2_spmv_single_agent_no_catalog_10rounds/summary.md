# Optimization result

Benchmark: memory_spmv
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1520

Best: round_05_block-linear-contiguous-grid+l2-persistence-window-for-x+8-rows-in-flight-per-warp+warp-per-row-coalescing at 1.9957x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 6.179 | 1.0000x |
| 1 | round_01_warp-per-row-coalescing+row-length-divergence-removal+4-rows-in-flight-per-warp+persistent-grid-stride-launch | - | True | 6.171 | 1.0025x |
| 2 | round_02_no-register-spills+single-row-ptr-batch-read+float4-packed-y-store+warp-per-row-coalescing | - | True | 3.754 | 1.6464x |
| 3 | round_03_8-rows-in-flight-per-warp+row-ptr-prefetch-off-critical-path+warp-per-row-coalescing+float4-packed-y-store | - | True | 3.562 | 1.7271x |
| 4 | round_04_l2-persistence-window-for-x+8-rows-in-flight-per-warp+row-ptr-prefetch-off-critical-path+warp-per-row-coalescing | - | True | 3.502 | 1.7675x |
| 5 | round_05_block-linear-contiguous-grid+l2-persistence-window-for-x+8-rows-in-flight-per-warp+warp-per-row-coalescing | - | True | 3.089 | 1.9957x |
| 6 | round_06_longer-lived-blocks+block-linear-contiguous-grid+l2-persistence-window-for-x+8-rows-in-flight-per-warp | - | True | 3.143 | 1.9631x |
| 7 | round_07_4-blocks-per-sm-occupancy+trimmed-register-live-set+block-linear-contiguous-grid+l2-persistence-window-for-x | - | True | 3.193 | 1.9352x |
| 8 | round_08_linear-l2-prefetch-of-x+l2-persistence-window-for-x+block-linear-contiguous-grid+8-rows-in-flight-per-warp | - | True | 3.194 | 1.9303x |
| 9 | round_09_streaming-y-stores+l2-persistence-window-for-x+block-linear-contiguous-grid+8-rows-in-flight-per-warp | - | True | 3.203 | 1.9264x |
| 10 | round_10_8-consecutive-batches-per-block+block-linear-contiguous-grid+l2-persistence-window-for-x+8-rows-in-flight-per-warp | - | True | 3.233 | 1.9092x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 11,
  "gpu_invocations": 452,
  "cost_usd": 0.15197644,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1335.786943330997,
  "input_tokens": 1081736,
  "output_tokens": 156348,
  "reasoning_tokens": 134147,
  "reasoning_tokens_reported_responses": 11,
  "reasoning_tokens_missing_responses": 0
}
```
