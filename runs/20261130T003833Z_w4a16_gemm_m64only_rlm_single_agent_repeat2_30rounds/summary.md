# Optimization result

Benchmark: memory_w4a16_gemm_m64
Status: complete
Reason: Completed all 30 optimization rounds
Mode: profiler_guided
Estimated model cost: $2.1301

Best: round_17_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse at 57.1902x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 5.468 | 1.0000x |
| 1 | round_01_missing-reuse+exposed-load-latency-synchronous-loads+producer-consumer-conflicts | - | False | - | - |
| 2 | round_02_missing-reuse | - | True | 0.2591 | 20.8458x |
| 3 | round_03_missing-reuse+exposed-load-latency-synchronous-loads+producer-consumer-conflicts | - | True | 0.127 | 42.4744x |
| 4 | round_04_missing-reuse+exposed-load-latency-synchronous-loads+producer-consumer-conflicts | - | True | 0.1198 | 45.1838x |
| 5 | round_05_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | True | 0.1219 | 41.4270x |
| 6 | round_06_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | True | 0.119 | 45.4040x |
| 7 | round_07_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | True | 0.1229 | 41.1542x |
| 8 | round_08_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | True | 0.1434 | 37.8393x |
| 9 | round_09_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | True | 0.1208 | 44.6908x |
| 10 | round_10_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | True | 0.119 | 44.0971x |
| 11 | round_11_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | True | 0.1219 | 41.7479x |
| 12 | round_12_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | True | 0.1181 | 42.9007x |
| 13 | round_13_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | True | 0.1162 | 46.7469x |
| 14 | round_14_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | True | 0.1167 | 46.4641x |
| 15 | round_15_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | True | 0.1135 | 47.7420x |
| 16 | round_16_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | True | 0.09421 | 55.2984x |
| 17 | round_17_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | True | 0.09421 | 57.1902x |
| 18 | round_18_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | True | 0.1167 | 46.4442x |
| 19 | round_19_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | True | 0.0983 | 52.1567x |
| 20 | round_20_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | False | - | - |
| 21 | round_21_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | False | - | - |
| 22 | round_22_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | True | 0.09523 | 56.7355x |
| 23 | round_23_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | True | 0.1165 | 46.1679x |
| 24 | round_24_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | False | - | - |
| 25 | round_25_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | True | 0.09421 | 53.7554x |
| 26 | round_26_exposed-load-latency-synchronous-loads+missing-reuse+producer-consumer-conflicts | - | True | 0.1126 | 47.7568x |
| 27 | round_27_missing-reuse+exposed-load-latency-synchronous-loads+producer-consumer-conflicts | - | False | - | - |
| 28 | round_28_missing-reuse+exposed-load-latency-synchronous-loads+producer-consumer-conflicts | - | True | 0.09411 | 56.2317x |
| 29 | round_29_missing-reuse+exposed-load-latency-synchronous-loads+producer-consumer-conflicts | - | True | 0.09875 | 51.3649x |
| 30 | round_30_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse | - | True | 0.1075 | 49.7517x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 174,
  "gpu_invocations": 575,
  "cost_usd": 2.1301099680000006,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 4711.7918419370035,
  "input_tokens": 19546740,
  "output_tokens": 729692,
  "reasoning_tokens": 594763,
  "reasoning_tokens_reported_responses": 174,
  "reasoning_tokens_missing_responses": 0
}
```
