# Optimization result

Benchmark: gemm_splitk_k256k
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.4271

Best: round_04_exposed-load-latency-synchronous-loads+producer-consumer-conflicts at 13.4201x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 38.73 | 1.0000x |
| 1 | round_01_exposed-load-latency-synchronous-loads+unvectorized-loads+global-atomics-and-cross-block-exchange | 0 | True | 6.856 | 5.6603x |
| 2 | round_02_bank-conflicts+exposed-load-latency-synchronous-loads | 1 | True | 4.878 | 7.9613x |
| 3 | round_03_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | 2 | True | 4.819 | 8.0578x |
| 4 | round_04_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | 3 | True | 2.895 | 13.4201x |
| 5 | round_05_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | 4 | True | 4.661 | 8.3210x |
| 6 | round_06_exposed-load-latency-synchronous-loads | 4 | True | 2.958 | 13.1279x |
| 7 | round_07_global-atomics-and-cross-block-exchange | 4 | True | 5.585 | 6.9578x |
| 8 | round_08_producer-consumer-conflicts+exposed-load-latency-synchronous-loads+bank-conflicts | 4 | True | 4.581 | 8.4699x |
| 9 | round_09_global-atomics-and-cross-block-exchange | 4 | True | 3.533 | 10.9812x |
| 10 | round_10_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 4 | True | 4.654 | 8.3426x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 77,
  "gpu_invocations": 372,
  "cost_usd": 0.427090566,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 5629.213420474996,
  "input_tokens": 2035011,
  "output_tokens": 774352,
  "reasoning_tokens": 695956,
  "reasoning_tokens_reported_responses": 77,
  "reasoning_tokens_missing_responses": 0
}
```
