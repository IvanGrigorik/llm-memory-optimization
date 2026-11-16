# Optimization result

Benchmark: gemm_splitk_k256k
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.2633

Best: round_09_missing-reuse+producer-consumer-conflicts+exposed-load-latency-synchronous-loads+bank-conflicts at 7.0609x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 38.93 | 1.0000x |
| 1 | round_01_exposed-load-latency-synchronous-loads+bank-conflicts+missing-reuse+unvectorized-loads+global-atomics-and-cross-block-exchange | - | True | 6.733 | 5.7677x |
| 2 | round_02_missing-reuse+producer-consumer-conflicts+global-atomics-and-cross-block-exchange+bank-conflicts+exposed-load-latency-synchronous-loads | - | True | 5.711 | 6.8132x |
| 3 | round_03_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse+bank-conflicts | - | True | 6.281 | 6.1956x |
| 4 | round_04_producer-consumer-conflicts+exposed-load-latency-synchronous-loads+missing-reuse+bank-conflicts | - | True | 5.885 | 6.6099x |
| 5 | round_05_missing-reuse+producer-consumer-conflicts+exposed-load-latency-synchronous-loads+bank-conflicts+global-atomics-and-cross-block-exchange | - | True | 6.6 | 5.8974x |
| 6 | round_06_missing-reuse+producer-consumer-conflicts+exposed-load-latency-synchronous-loads+bank-conflicts+global-atomics-and-cross-block-exchange | - | True | 6.124 | 6.3478x |
| 7 | round_07_missing-reuse+producer-consumer-conflicts+exposed-load-latency-synchronous-loads+bank-conflicts+global-atomics-and-cross-block-exchange | - | True | 6.203 | 6.2758x |
| 8 | round_08_missing-reuse+producer-consumer-conflicts+exposed-load-latency-synchronous-loads+bank-conflicts | - | True | 5.789 | 6.7271x |
| 9 | round_09_missing-reuse+producer-consumer-conflicts+exposed-load-latency-synchronous-loads+bank-conflicts | - | True | 5.519 | 7.0609x |
| 10 | round_10_producer-consumer-conflicts+exposed-load-latency-synchronous-loads+missing-reuse+bank-conflicts | - | True | 5.882 | 6.6234x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 16,
  "gpu_invocations": 342,
  "cost_usd": 0.263348442,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1680.5576516069996,
  "input_tokens": 2040081,
  "output_tokens": 215716,
  "reasoning_tokens": 172345,
  "reasoning_tokens_reported_responses": 16,
  "reasoning_tokens_missing_responses": 0
}
```
