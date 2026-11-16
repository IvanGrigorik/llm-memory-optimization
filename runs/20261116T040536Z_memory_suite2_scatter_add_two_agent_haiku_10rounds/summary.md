# Optimization result

Benchmark: memory_scatter_add
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1552

Best: round_07_unfused-kernels-intermediate-round-trips-dram at 1.3667x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 4.752 | 1.0000x |
| 1 | round_01_unvectorized-loads+exposed-load-latency-synchronous-loads | 0 | True | 13.08 | 0.3633x |
| 2 | round_02_unvectorized-loads | 0 | True | 4.876 | 0.9745x |
| 3 | round_03_global-atomics-and-cross-block-exchange | 0 | True | 3.99 | 1.1906x |
| 4 | round_04_bank-conflicts | 3 | True | 3.966 | 1.1972x |
| 5 | round_05_exposed-load-latency-synchronous-loads | 4 | True | 3.981 | 1.1934x |
| 6 | round_06_missing-reuse | 4 | True | 3.965 | 1.1985x |
| 7 | round_07_unfused-kernels-intermediate-round-trips-dram | 6 | True | 3.473 | 1.3667x |
| 8 | round_08_exposed-load-latency-synchronous-loads | 7 | True | 3.474 | 1.3662x |
| 9 | round_09_unvectorized-loads | 7 | True | 3.498 | 1.3569x |
| 10 | round_10_producer-consumer-conflicts | 7 | True | 3.479 | 1.3643x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 48,
  "gpu_invocations": 452,
  "cost_usd": 0.1551554,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1346.6211950680154,
  "input_tokens": 573174,
  "output_tokens": 195676,
  "reasoning_tokens": 144467,
  "reasoning_tokens_reported_responses": 48,
  "reasoning_tokens_missing_responses": 0
}
```
