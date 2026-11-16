# Optimization result

Benchmark: gemm_square_16k
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1341

Best: round_08_producer-consumer-conflicts at 5.4310x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 355 | 1.0000x |
| 1 | round_01_bank-conflicts+unvectorized-loads+exposed-load-latency-synchronous-loads+missing-reuse | 0 | True | 112.2 | 3.5449x |
| 2 | round_02_producer-consumer-conflicts+bank-conflicts | 1 | True | 80.85 | 4.9080x |
| 3 | round_03_bank-conflicts+producer-consumer-conflicts | 2 | True | 83.28 | 4.7981x |
| 4 | round_04_missing-reuse | 2 | True | 78.16 | 5.1122x |
| 5 | round_05_missing-reuse | 4 | True | 75.57 | 5.2678x |
| 6 | round_06_producer-consumer-conflicts | 5 | True | 75.83 | 5.2414x |
| 7 | round_07_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 5 | True | 74.82 | 5.3071x |
| 8 | round_08_producer-consumer-conflicts | 7 | True | 73.22 | 5.4310x |
| 9 | round_09_producer-consumer-conflicts | 8 | True | 73.31 | 5.4220x |
| 10 | round_10_producer-consumer-conflicts | 8 | True | 76.08 | 5.2258x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 45,
  "gpu_invocations": 322,
  "cost_usd": 0.1340922,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 2140.411248351913,
  "input_tokens": 528357,
  "output_tokens": 162513,
  "reasoning_tokens": 108411,
  "reasoning_tokens_reported_responses": 45,
  "reasoning_tokens_missing_responses": 0
}
```
