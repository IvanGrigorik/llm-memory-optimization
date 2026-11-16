# Optimization result

Benchmark: gemm_splitk_k256k
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1790

Best: round_08_producer-consumer-conflicts at 14.5651x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 39.14 | 1.0000x |
| 1 | round_01_global-atomics-and-cross-block-exchange+exposed-load-latency-synchronous-loads+bank-conflicts | 0 | True | 6.93 | 5.6121x |
| 2 | round_02_bank-conflicts+producer-consumer-conflicts | 1 | True | 6.39 | 6.0784x |
| 3 | round_03_missing-reuse+producer-consumer-conflicts | 2 | True | 4.845 | 8.0253x |
| 4 | round_04_producer-consumer-conflicts | 3 | True | 2.76 | 14.0679x |
| 5 | round_05_global-atomics-and-cross-block-exchange | 4 | True | 2.706 | 14.3438x |
| 6 | round_06_producer-consumer-conflicts | 5 | True | 5.114 | 7.5955x |
| 7 | round_07_global-atomics-and-cross-block-exchange+producer-consumer-conflicts | 5 | True | 4.927 | 7.8801x |
| 8 | round_08_producer-consumer-conflicts | 5 | True | 2.668 | 14.5651x |
| 9 | round_09_producer-consumer-conflicts | 8 | True | 4.549 | 8.5359x |
| 10 | round_10_global-atomics-and-cross-block-exchange+producer-consumer-conflicts | 8 | True | 4.925 | 7.8895x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 52,
  "gpu_invocations": 322,
  "cost_usd": 0.17901730000000005,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1191.7876516070028,
  "input_tokens": 732578,
  "output_tokens": 211519,
  "reasoning_tokens": 154580,
  "reasoning_tokens_reported_responses": 52,
  "reasoning_tokens_missing_responses": 0
}
```
