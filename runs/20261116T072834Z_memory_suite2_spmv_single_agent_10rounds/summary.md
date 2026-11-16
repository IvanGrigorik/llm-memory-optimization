# Optimization result

Benchmark: memory_spmv
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1491

Best: round_10_uncoalesced-access+exposed-load-latency-synchronous-loads+missing-reuse at 2.0564x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 6.149 | 1.0000x |
| 1 | round_01_exposed-load-latency-synchronous-loads+uncoalesced-access | - | True | 7.124 | 0.8646x |
| 2 | round_02_exposed-load-latency-synchronous-loads+uncoalesced-access+missing-reuse | - | True | 5.388 | 1.1402x |
| 3 | round_03_exposed-load-latency-synchronous-loads+uncoalesced-access+missing-reuse | - | True | 3.672 | 1.6767x |
| 4 | round_04_exposed-load-latency-synchronous-loads+uncoalesced-access+missing-reuse | - | True | 4.033 | 1.5264x |
| 5 | round_05_exposed-load-latency-synchronous-loads+uncoalesced-access+missing-reuse | - | True | 3.536 | 1.7492x |
| 6 | round_06_uncoalesced-access+exposed-load-latency-synchronous-loads+missing-reuse+bank-conflicts | - | True | 6.349 | 0.9702x |
| 7 | round_07_uncoalesced-access+exposed-load-latency-synchronous-loads+missing-reuse+global-atomics-and-cross-block-exchange | - | True | 3.779 | 1.6331x |
| 8 | round_08_uncoalesced-access+exposed-load-latency-synchronous-loads+missing-reuse | - | True | 3.099 | 1.9908x |
| 9 | round_09_uncoalesced-access+exposed-load-latency-synchronous-loads+missing-reuse | - | True | 3.206 | 1.9239x |
| 10 | round_10_uncoalesced-access+exposed-load-latency-synchronous-loads+missing-reuse | - | True | 3.005 | 2.0564x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 10,
  "gpu_invocations": 452,
  "cost_usd": 0.149079364,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1447.8509187979944,
  "input_tokens": 1019348,
  "output_tokens": 167290,
  "reasoning_tokens": 150603,
  "reasoning_tokens_reported_responses": 10,
  "reasoning_tokens_missing_responses": 0
}
```
