# Optimization result

Benchmark: kernelbench_l1_40_layernorm
Status: complete
Reason: Completed all 5 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1949

Best: round_02_over-wide-data-types+missing-reuse at 9.0238x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 7.264 | 1.0000x |
| 1 | round_01_exposed-load-latency-synchronous-loads+global-atomics-and-cross-block-exchange+unvectorized-loads | 0 | True | 1.065 | 6.5445x |
| 2 | round_02_over-wide-data-types+missing-reuse | 1 | True | 0.7729 | 9.0238x |
| 3 | round_03_exposed-load-latency-synchronous-loads+missing-reuse | 2 | True | 0.8919 | 7.8267x |
| 4 | round_04_over-wide-data-types+exposed-load-latency-synchronous-loads+global-atomics-and-cross-block-exchange | 2 | True | 0.8131 | 8.6071x |
| 5 | round_05_global-atomics-and-cross-block-exchange+exposed-load-latency-synchronous-loads | 2 | True | 0.8243 | 8.4933x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 44,
  "gpu_invocations": 273,
  "cost_usd": 0.19485496800000002,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 2834.223657979048,
  "input_tokens": 1064736,
  "output_tokens": 307860,
  "reasoning_tokens": 257828,
  "reasoning_tokens_reported_responses": 44,
  "reasoning_tokens_missing_responses": 0
}
```
