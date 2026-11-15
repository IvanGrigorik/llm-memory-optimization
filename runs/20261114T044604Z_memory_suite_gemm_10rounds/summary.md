# Optimization result

Benchmark: memory_gemm
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.3439

Best: round_07_producer-consumer-conflicts+missing-reuse at 5.3046x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 3.666 | 1.0000x |
| 1 | round_01_exposed-load-latency-synchronous-loads+unvectorized-loads+bank-conflicts | 0 | True | 0.8785 | 4.1728x |
| 2 | round_02_bank-conflicts+producer-consumer-conflicts | 1 | True | 0.897 | 4.0868x |
| 3 | round_03_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | 2 | True | 1.175 | 3.1183x |
| 4 | round_04_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | 2 | True | 0.79 | 4.5608x |
| 5 | round_05_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 4 | True | 0.7035 | 5.2111x |
| 6 | round_06_producer-consumer-conflicts+missing-reuse | 5 | True | 0.7639 | 4.7565x |
| 7 | round_07_producer-consumer-conflicts+missing-reuse | 5 | True | 0.6911 | 5.3046x |
| 8 | round_08_missing-reuse+producer-consumer-conflicts | 7 | True | 0.6912 | 5.2593x |
| 9 | round_09_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | 7 | True | 0.6912 | 4.8711x |
| 10 | round_10_missing-reuse+producer-consumer-conflicts | 7 | True | 0.7407 | 5.1307x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 75,
  "gpu_invocations": 500,
  "cost_usd": 0.343922964,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 4776.039567132946,
  "input_tokens": 1639005,
  "output_tokens": 623471,
  "reasoning_tokens": 543601,
  "reasoning_tokens_reported_responses": 75,
  "reasoning_tokens_missing_responses": 0
}
```
