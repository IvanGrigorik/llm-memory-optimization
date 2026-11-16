# Optimization result

Benchmark: memory_spmv
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1680

Best: round_10_exposed-load-latency-synchronous-loads at 2.0144x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 6.119 | 1.0000x |
| 1 | round_01_exposed-load-latency-synchronous-loads+uncoalesced-access | - | True | 4.549 | 1.3450x |
| 2 | round_02_bank-conflicts+exposed-load-latency-synchronous-loads | - | True | 5.104 | 1.1994x |
| 3 | round_03_exposed-load-latency-synchronous-loads | - | True | 4.267 | 1.4384x |
| 4 | round_04_bank-conflicts+exposed-load-latency-synchronous-loads | - | True | 4.302 | 1.4240x |
| 5 | round_05_exposed-load-latency-synchronous-loads+unvectorized-loads | - | True | 3.091 | 1.9811x |
| 6 | round_06_exposed-load-latency-synchronous-loads | - | True | 3.125 | 1.9549x |
| 7 | round_07_exposed-load-latency-synchronous-loads | - | True | 3.273 | 1.8766x |
| 8 | round_08_exposed-load-latency-synchronous-loads+bank-conflicts | - | True | 3.1 | 1.9771x |
| 9 | round_09_exposed-load-latency-synchronous-loads+bank-conflicts | - | True | 3.1 | 1.9771x |
| 10 | round_10_exposed-load-latency-synchronous-loads | - | True | 3.049 | 2.0144x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 12,
  "gpu_invocations": 452,
  "cost_usd": 0.1680009,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 769.1442046609882,
  "input_tokens": 1142854,
  "output_tokens": 107431,
  "reasoning_tokens": 76875,
  "reasoning_tokens_reported_responses": 12,
  "reasoning_tokens_missing_responses": 0
}
```
