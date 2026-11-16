# Optimization result

Benchmark: gemm_decode_m32
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1310

Best: round_10_missing-reuse+exposed-load-latency-synchronous-loads+producer-consumer-conflicts at 1.5860x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 0.8119 | 1.0000x |
| 1 | round_01_exposed-load-latency-synchronous-loads+unvectorized-loads+bank-conflicts+producer-consumer-conflicts | - | True | 0.5412 | 1.5061x |
| 2 | round_02_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | - | True | 0.5448 | 1.5266x |
| 3 | round_03_producer-consumer-conflicts+exposed-load-latency-synchronous-loads+missing-reuse | - | True | 0.5417 | 1.5036x |
| 4 | round_04_missing-reuse+exposed-load-latency-synchronous-loads | - | True | 0.5404 | 1.5064x |
| 5 | round_05_producer-consumer-conflicts+exposed-load-latency-synchronous-loads+bank-conflicts | - | True | 0.5396 | 1.5104x |
| 6 | round_06_missing-reuse+producer-consumer-conflicts+bank-conflicts | - | True | 0.5376 | 1.5162x |
| 7 | round_07_missing-reuse+exposed-load-latency-synchronous-loads+global-atomics-and-cross-block-exchange | - | True | 0.5499 | 1.4822x |
| 8 | round_08_producer-consumer-conflicts+exposed-load-latency-synchronous-loads+bank-conflicts | - | True | 0.5404 | 1.5083x |
| 9 | round_09_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+bank-conflicts | - | True | 0.5366 | 1.5189x |
| 10 | round_10_missing-reuse+exposed-load-latency-synchronous-loads+producer-consumer-conflicts | - | True | 0.5376 | 1.5860x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 16,
  "gpu_invocations": 322,
  "cost_usd": 0.13101430000000003,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 357.44696698700136,
  "input_tokens": 994653,
  "output_tokens": 63098,
  "reasoning_tokens": 24026,
  "reasoning_tokens_reported_responses": 16,
  "reasoning_tokens_missing_responses": 0
}
```
