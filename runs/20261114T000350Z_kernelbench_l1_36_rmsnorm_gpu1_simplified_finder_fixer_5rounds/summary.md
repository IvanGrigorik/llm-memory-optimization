# Optimization result

Benchmark: kernelbench_l1_36_rmsnorm
Status: running
Reason: Original validated and measured
Mode: profiler_guided
Estimated model cost: $0.1104

Best: round_02_unvectorized-loads at 1.5451x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 28.3 | 1.0000x |
| 1 | round_01_unfused-kernels-intermediate-round-trips-dram+unvectorized-loads | 0 | True | 18.67 | 1.5172x |
| 2 | round_02_unvectorized-loads | 1 | True | 18.34 | 1.5451x |
| 3 | round_03_unvectorized-loads+exposed-load-latency-synchronous-loads | 2 | True | 18.96 | 1.4950x |
| 4 | round_04_unvectorized-loads+exposed-load-latency-synchronous-loads | 2 | True | 18.62 | 1.5224x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 37,
  "gpu_invocations": 259,
  "cost_usd": 0.11037808600000001,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 2216.2571103110095,
  "input_tokens": 522842,
  "output_tokens": 201155,
  "reasoning_tokens": 152204,
  "reasoning_tokens_reported_responses": 36,
  "reasoning_tokens_missing_responses": 0
}
```
