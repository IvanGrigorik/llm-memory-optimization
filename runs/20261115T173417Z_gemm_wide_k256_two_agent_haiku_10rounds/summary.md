# Optimization result

Benchmark: gemm_wide_k256
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1514

Best: round_02_bank-conflicts at 3.6691x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 20.81 | 1.0000x |
| 1 | round_01_bank-conflicts+exposed-load-latency-synchronous-loads | 0 | True | 9.355 | 2.0727x |
| 2 | round_02_bank-conflicts | 1 | True | 5.146 | 3.6691x |
| 3 | round_03_producer-consumer-conflicts | 2 | True | 5.844 | 3.3173x |
| 4 | round_04_exposed-load-latency-synchronous-loads+bank-conflicts | 2 | True | 6.98 | 2.7409x |
| 5 | round_05_exposed-load-latency-synchronous-loads | 2 | True | 6.794 | 2.8154x |
| 6 | round_06_bank-conflicts | 2 | True | 8.283 | 2.3407x |
| 7 | round_07_producer-consumer-conflicts | 2 | True | 6.388 | 2.9950x |
| 8 | round_08_exposed-load-latency-synchronous-loads | 2 | True | 8.455 | 2.2624x |
| 9 | round_09_bank-conflicts | 2 | True | 7.532 | 2.5399x |
| 10 | round_10_bank-conflicts | 2 | True | 7.712 | 2.4806x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 53,
  "gpu_invocations": 322,
  "cost_usd": 0.15143379999999998,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1039.3198907470069,
  "input_tokens": 746433,
  "output_tokens": 153581,
  "reasoning_tokens": 106915,
  "reasoning_tokens_reported_responses": 53,
  "reasoning_tokens_missing_responses": 0
}
```
