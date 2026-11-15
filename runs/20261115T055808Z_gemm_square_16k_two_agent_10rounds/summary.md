# Optimization result

Benchmark: gemm_square_16k
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.3196

Best: round_06_producer-consumer-conflicts+exposed-load-latency-synchronous-loads at 4.8895x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 350.1 | 1.0000x |
| 1 | round_01_exposed-load-latency-synchronous-loads+unvectorized-loads+missing-reuse+bank-conflicts | 0 | True | 117.9 | 3.3040x |
| 2 | round_02_producer-consumer-conflicts+bank-conflicts+missing-reuse | 1 | True | 88.05 | 4.3847x |
| 3 | round_03_missing-reuse+producer-consumer-conflicts | 2 | True | 79.91 | 4.8756x |
| 4 | round_04_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 3 | True | 83.7 | 4.6567x |
| 5 | round_05_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 3 | True | 85.85 | 4.5608x |
| 6 | round_06_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 3 | True | 79.78 | 4.8895x |
| 7 | round_07_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 6 | True | 79.93 | 4.8621x |
| 8 | round_08_exposed-load-latency-synchronous-loads | 6 | True | 86.25 | 4.5132x |
| 9 | round_09_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 6 | True | 82.7 | 4.7193x |
| 10 | round_10_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 6 | True | 80.71 | 4.8509x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 77,
  "gpu_invocations": 332,
  "cost_usd": 0.3196270979999999,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 4566.672240691027,
  "input_tokens": 1642203,
  "output_tokens": 539766,
  "reasoning_tokens": 480625,
  "reasoning_tokens_reported_responses": 77,
  "reasoning_tokens_missing_responses": 0
}
```
