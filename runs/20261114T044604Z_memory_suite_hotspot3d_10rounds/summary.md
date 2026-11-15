# Optimization result

Benchmark: rodinia_hotspot3d
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.3471

Best: round_08_exposed-load-latency-synchronous-loads at 1.1816x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 0.009216 | 1.0000x |
| 1 | round_01_missing-reuse+unvectorized-loads | 0 | True | 0.008016 | 1.1218x |
| 2 | round_02_exposed-load-latency-synchronous-loads | 1 | True | 0.007984 | 1.1283x |
| 3 | round_03_missing-reuse+uncoalesced-access | 2 | True | 0.00848 | 1.0491x |
| 4 | round_04_uncoalesced-access+exposed-load-latency-synchronous-loads | 2 | True | 0.008192 | 1.1250x |
| 5 | round_05_missing-reuse+bank-conflicts | 4 | True | 0.008192 | 1.1250x |
| 6 | round_06_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | 4 | True | 0.008272 | 1.0890x |
| 7 | round_07_missing-reuse+exposed-load-latency-synchronous-loads | 5 | True | 0.008192 | 1.0996x |
| 8 | round_08_exposed-load-latency-synchronous-loads | 2 | True | 0.007664 | 1.1816x |
| 9 | round_09_missing-reuse+producer-consumer-conflicts+bank-conflicts | 8 | True | 0.01126 | 0.8040x |
| 10 | round_10_exposed-load-latency-synchronous-loads+unvectorized-loads | 8 | True | 0.008192 | 1.1250x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 83,
  "gpu_invocations": 378,
  "cost_usd": 0.34705935600000004,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 4660.960164299002,
  "input_tokens": 1824054,
  "output_tokens": 572456,
  "reasoning_tokens": 510140,
  "reasoning_tokens_reported_responses": 83,
  "reasoning_tokens_missing_responses": 0
}
```
