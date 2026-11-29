# Optimization result

Benchmark: memory_w4a16_gemm
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $2.5041

Best: round_00_baseline at 1.0000x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 0.1772 | 1.0000x |
| 1 | round_01_uncoalesced-access+unvectorized-loads+over-wide-data-types | 0 | False | - | - |
| 2 | round_02_unvectorized-loads+uncoalesced-access | 0 | False | - | - |
| 3 | round_03_uncoalesced-access+unvectorized-loads | 0 | False | - | - |
| 4 | round_04_uncoalesced-access+unvectorized-loads+exposed-load-latency-synchronous-loads | 0 | False | - | - |
| 5 | round_05_uncoalesced-access+missing-reuse+unvectorized-loads | 0 | False | - | - |
| 6 | round_06_uncoalesced-access+missing-reuse+unvectorized-loads | 0 | False | - | - |
| 7 | round_07_uncoalesced-access+unvectorized-loads+over-wide-data-types | 0 | False | - | - |
| 8 | round_08_uncoalesced-access+unvectorized-loads+exposed-load-latency-synchronous-loads | 0 | False | - | - |
| 9 | round_09_uncoalesced-access+unvectorized-loads+over-wide-data-types+missing-reuse | 0 | False | - | - |
| 10 | round_10_uncoalesced-access+unvectorized-loads+exposed-load-latency-synchronous-loads | 0 | False | - | - |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 699,
  "gpu_invocations": 301,
  "cost_usd": 2.504086983999998,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 3920.140900115948,
  "input_tokens": 24097775,
  "output_tokens": 484711,
  "reasoning_tokens": 0,
  "reasoning_tokens_reported_responses": 699,
  "reasoning_tokens_missing_responses": 0
}
```
