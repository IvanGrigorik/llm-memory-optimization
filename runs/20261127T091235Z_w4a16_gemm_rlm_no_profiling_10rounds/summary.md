# Optimization result

Benchmark: memory_w4a16_gemm
Status: complete
Reason: Completed all 10 optimization rounds
Mode: source_only
Estimated model cost: $2.4093

Best: round_08_uncoalesced-access+missing-reuse+unvectorized-loads at 1.5459x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 0.1873 | 1.0000x |
| 1 | round_01_unvectorized-loads+missing-reuse | 0 | False | - | - |
| 2 | round_02_missing-reuse+unvectorized-loads+exposed-load-latency-synchronous-loads | 0 | False | - | - |
| 3 | round_03_unvectorized-loads+missing-reuse+global-atomics-and-cross-block-exchange | 0 | False | - | - |
| 4 | round_04_uncoalesced-access+missing-reuse+unvectorized-loads | 0 | False | - | - |
| 5 | round_05_missing-reuse+exposed-load-latency-synchronous-loads+uncoalesced-access | 0 | False | - | - |
| 6 | round_06_missing-reuse+unvectorized-loads+uncoalesced-access | 0 | False | - | - |
| 7 | round_07_unvectorized-loads+missing-reuse+exposed-load-latency-synchronous-loads | 0 | False | - | - |
| 8 | round_08_uncoalesced-access+missing-reuse+unvectorized-loads | 0 | True | 0.1634 | 1.5459x |
| 9 | round_09_missing-reuse+unvectorized-loads+exposed-load-latency-synchronous-loads | 8 | False | - | - |
| 10 | round_10_unvectorized-loads | 8 | True | 0.1647 | 1.1730x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 643,
  "gpu_invocations": 532,
  "cost_usd": 2.4092549320000005,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 3463.4233958380064,
  "input_tokens": 23371364,
  "output_tokens": 404290,
  "reasoning_tokens": 0,
  "reasoning_tokens_reported_responses": 643,
  "reasoning_tokens_missing_responses": 0
}
```
