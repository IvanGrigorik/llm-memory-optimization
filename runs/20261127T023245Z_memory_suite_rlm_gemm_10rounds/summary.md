# Optimization result

Benchmark: memory_gemm
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.7278

Best: round_10_producer-consumer-conflicts+exposed-load-latency-synchronous-loads+missing-reuse at 5.6245x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 2.566 | 1.0000x |
| 1 | round_01_exposed-load-latency-synchronous-loads+unvectorized-loads+bank-conflicts | 0 | True | 0.8366 | 4.4199x |
| 2 | round_02_missing-reuse+producer-consumer-conflicts+uncoalesced-access | 1 | True | 0.7241 | 5.1054x |
| 3 | round_03_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | 2 | True | 0.7158 | 4.8462x |
| 4 | round_04_producer-consumer-conflicts+exposed-load-latency-synchronous-loads+bank-conflicts | 3 | True | 0.6615 | 5.5415x |
| 5 | round_05_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | 4 | True | 0.6819 | 5.1048x |
| 6 | round_06_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 4 | True | 0.6758 | 3.8007x |
| 7 | round_07_producer-consumer-conflicts+exposed-load-latency-synchronous-loads+bank-conflicts | 4 | True | 0.6653 | 5.5111x |
| 8 | round_08_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+bank-conflicts | 4 | True | 0.6568 | 5.5819x |
| 9 | round_09_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 8 | True | 0.652 | 3.9472x |
| 10 | round_10_producer-consumer-conflicts+exposed-load-latency-synchronous-loads+missing-reuse | 9 | True | 0.6517 | 5.6245x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 209,
  "gpu_invocations": 462,
  "cost_usd": 0.7278291439999998,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 5541.314851463074,
  "input_tokens": 5696152,
  "output_tokens": 576892,
  "reasoning_tokens": 490528,
  "reasoning_tokens_reported_responses": 209,
  "reasoning_tokens_missing_responses": 0
}
```
