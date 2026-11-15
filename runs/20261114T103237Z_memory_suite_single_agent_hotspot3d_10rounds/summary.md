# Optimization result

Benchmark: rodinia_hotspot3d
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.2861

Best: round_10_missing-reuse+unvectorized-loads+exposed-load-latency-synchronous-loads at 1.2549x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 0.009248 | 1.0000x |
| 1 | round_01_unvectorized-loads+exposed-load-latency-synchronous-loads+missing-reuse | - | True | 0.00856 | 1.0542x |
| 2 | round_02_missing-reuse+unvectorized-loads+exposed-load-latency-synchronous-loads | - | True | 0.008192 | 1.1250x |
| 3 | round_03_missing-reuse+unvectorized-loads+exposed-load-latency-synchronous-loads | - | True | 0.008192 | 1.1113x |
| 4 | round_04_missing-reuse+unvectorized-loads+exposed-load-latency-synchronous-loads | - | True | 0.008368 | 1.0803x |
| 5 | round_05_missing-reuse+exposed-load-latency-synchronous-loads+unvectorized-loads | - | True | 0.01008 | 0.8857x |
| 6 | round_06_exposed-load-latency-synchronous-loads+unvectorized-loads+missing-reuse | - | True | 0.008192 | 1.1250x |
| 7 | round_07_missing-reuse+exposed-load-latency-synchronous-loads+unvectorized-loads | - | True | 0.009248 | 0.9619x |
| 8 | round_08_missing-reuse+unvectorized-loads+exposed-load-latency-synchronous-loads | - | True | 0.008192 | 1.1035x |
| 9 | round_09_missing-reuse+producer-consumer-conflicts+unvectorized-loads | - | True | 0.01024 | 0.8984x |
| 10 | round_10_missing-reuse+unvectorized-loads+exposed-load-latency-synchronous-loads | - | True | 0.007344 | 1.2549x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 17,
  "gpu_invocations": 362,
  "cost_usd": 0.286058178,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1709.1174882759806,
  "input_tokens": 2301087,
  "output_tokens": 205958,
  "reasoning_tokens": 170077,
  "reasoning_tokens_reported_responses": 17,
  "reasoning_tokens_missing_responses": 0
}
```
