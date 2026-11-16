# Optimization result

Benchmark: memory_paged_attention
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1550

Best: round_09_exposed-load-latency-synchronous-loads+missing-reuse at 4.5632x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 11.31 | 1.0000x |
| 1 | round_01_missing-reuse+unvectorized-loads+exposed-load-latency-synchronous-loads | - | True | 2.585 | 4.1413x |
| 2 | round_02_missing-reuse+exposed-load-latency-synchronous-loads | - | True | 2.619 | 4.1896x |
| 3 | round_03_exposed-load-latency-synchronous-loads | - | True | 2.74 | 4.0837x |
| 4 | round_04_exposed-load-latency-synchronous-loads | - | True | 2.592 | 4.3275x |
| 5 | round_05_exposed-load-latency-synchronous-loads+missing-reuse | - | True | 2.58 | 4.4199x |
| 6 | round_06_exposed-load-latency-synchronous-loads+missing-reuse | - | True | 2.544 | 4.3311x |
| 7 | round_07_exposed-load-latency-synchronous-loads+missing-reuse | - | True | 2.584 | 4.3591x |
| 8 | round_08_exposed-load-latency-synchronous-loads+missing-reuse | - | True | 2.542 | 4.5159x |
| 9 | round_09_exposed-load-latency-synchronous-loads+missing-reuse | - | True | 2.535 | 4.5632x |
| 10 | round_10_exposed-load-latency-synchronous-loads+missing-reuse | - | True | 2.59 | 4.2554x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 17,
  "gpu_invocations": 452,
  "cost_usd": 0.15498289999999998,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 811.7732979420107,
  "input_tokens": 1211694,
  "output_tokens": 67627,
  "reasoning_tokens": 21800,
  "reasoning_tokens_reported_responses": 17,
  "reasoning_tokens_missing_responses": 0
}
```
