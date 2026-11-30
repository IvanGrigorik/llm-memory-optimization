# Optimization result

Benchmark: gemm_decode_m1
Status: complete
Reason: Completed all 20 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1602

Best: round_17_exposed-load-latency-synchronous-loads+missing-reuse+gemv-streaming-for-m-1+bank-conflicts at 1.4726x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 0.7745 | 1.0000x |
| 1 | round_01_unvectorized-loads+missing-reuse+exposed-load-latency-synchronous-loads+gemv-streaming-for-m-1 | - | True | 0.5407 | 1.4388x |
| 2 | round_02_exposed-load-latency-synchronous-loads+unvectorized-loads+gemv-streaming-for-m-1+fewer-shared-memory-instructions | - | True | 0.5407 | 1.4363x |
| 3 | round_03_exposed-load-latency-synchronous-loads+missing-reuse+gemv-streaming-for-m-1+cache-eviction-hints | - | True | 0.5343 | 1.4544x |
| 4 | round_04_missing-reuse+exposed-load-latency-synchronous-loads+gemv-streaming-for-m-1+cache-eviction-hints | - | True | 0.5308 | 1.4675x |
| 5 | round_05_missing-reuse+exposed-load-latency-synchronous-loads+gemv-streaming-for-m-1+cache-eviction-hints | - | True | 0.5304 | 1.4653x |
| 6 | round_06_exposed-load-latency-synchronous-loads+missing-reuse+gemv-streaming-for-m-1+cache-eviction-hints | - | True | 0.5294 | 1.4681x |
| 7 | round_07_exposed-load-latency-synchronous-loads+bank-conflicts+gemv-streaming-for-m-1+cache-eviction-hints | - | True | 0.5304 | 1.4670x |
| 8 | round_08_missing-reuse+exposed-load-latency-synchronous-loads+gemv-streaming-for-m-1+cache-eviction-hints | - | True | 0.5306 | 1.4660x |
| 9 | round_09_cache-eviction-hints+gemv-streaming-for-m-1+missing-reuse | - | True | 0.5297 | 1.4645x |
| 10 | round_10_unvectorized-loads+missing-reuse+gemv-streaming-for-m-1+cache-eviction-hints | - | True | 0.5304 | 1.4646x |
| 11 | round_11_exposed-load-latency-synchronous-loads+missing-reuse+gemv-streaming-for-m-1+cache-eviction-hints | - | True | 0.5306 | 1.4649x |
| 12 | round_12_exposed-load-latency-synchronous-loads+missing-reuse+gemv-streaming-for-m-1+cache-eviction-hints | - | True | 0.5304 | 1.4631x |
| 13 | round_13_missing-reuse+exposed-load-latency-synchronous-loads+gemv-streaming-for-m-1+bank-conflicts | - | True | 0.5315 | 1.4661x |
| 14 | round_14_exposed-load-latency-synchronous-loads+bank-conflicts+gemv-streaming-for-m-1+cache-eviction-hints | - | True | 0.5294 | 1.4672x |
| 15 | round_15_missing-reuse+exposed-load-latency-synchronous-loads+gemv-streaming-for-m-1+cache-eviction-hints | - | True | 0.5305 | 1.4690x |
| 16 | round_16_exposed-load-latency-synchronous-loads+missing-reuse+gemv-streaming-for-m-1+cache-eviction-hints | - | True | 0.5309 | 1.4640x |
| 17 | round_17_exposed-load-latency-synchronous-loads+missing-reuse+gemv-streaming-for-m-1+bank-conflicts | - | True | 0.5294 | 1.4726x |
| 18 | round_18_exposed-load-latency-synchronous-loads+missing-reuse+gemv-streaming-for-m-1+cache-eviction-hints | - | True | 0.5307 | 1.4615x |
| 19 | round_19_missing-reuse+gemv-streaming-for-m-1+cache-eviction-hints+staggered-k-start-for-dram-bank-parallelism | - | True | 0.5335 | 1.4568x |
| 20 | round_20_unvectorized-loads+missing-reuse+cache-eviction-hints+gemv-streaming-for-m-1+l2-prefetch-size-hint | - | True | 0.5294 | 1.4716x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 39,
  "gpu_invocations": 486,
  "cost_usd": 0.16019325,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1206.4105148529925,
  "input_tokens": 1160850,
  "output_tokens": 157925,
  "reasoning_tokens": 132216,
  "reasoning_tokens_reported_responses": 39,
  "reasoning_tokens_missing_responses": 0
}
```
