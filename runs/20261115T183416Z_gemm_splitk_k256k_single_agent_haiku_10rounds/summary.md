# Optimization result

Benchmark: gemm_splitk_k256k
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1387

Best: round_07_producer-consumer-conflicts+bank-conflicts+exposed-load-latency-synchronous-loads at 14.1435x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 38.83 | 1.0000x |
| 1 | round_01_missing-reuse+exposed-load-latency-synchronous-loads+unvectorized-loads+bank-conflicts | - | True | 5.814 | 6.6767x |
| 2 | round_02_exposed-load-latency-synchronous-loads+bank-conflicts+producer-consumer-conflicts | - | True | 5.508 | 7.0714x |
| 3 | round_03_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | - | True | 5.606 | 6.9362x |
| 4 | round_04_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | - | True | 6.551 | 5.9460x |
| 5 | round_05_global-atomics-and-cross-block-exchange+exposed-load-latency-synchronous-loads | - | True | 5.578 | 6.9609x |
| 6 | round_06_missing-reuse+producer-consumer-conflicts+exposed-load-latency-synchronous-loads | - | True | 5.077 | 7.6633x |
| 7 | round_07_producer-consumer-conflicts+bank-conflicts+exposed-load-latency-synchronous-loads | - | True | 2.751 | 14.1435x |
| 8 | round_08_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | - | True | 4.829 | 8.0497x |
| 9 | round_09_missing-reuse+producer-consumer-conflicts | - | True | 2.756 | 14.1213x |
| 10 | round_10_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | - | True | 4.704 | 8.2780x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 12,
  "gpu_invocations": 322,
  "cost_usd": 0.1386553,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 614.9491688980052,
  "input_tokens": 943628,
  "output_tokens": 88585,
  "reasoning_tokens": 43331,
  "reasoning_tokens_reported_responses": 12,
  "reasoning_tokens_missing_responses": 0
}
```
