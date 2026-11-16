# Optimization result

Benchmark: memory_spmv
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1522

Best: round_07_uncoalesced-access+unvectorized-loads at 1.9968x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 6.518 | 1.0000x |
| 1 | round_01_uncoalesced-access+exposed-load-latency-synchronous-loads | 0 | True | 4.084 | 1.4981x |
| 2 | round_02_exposed-load-latency-synchronous-loads+unvectorized-loads | 1 | True | 3.492 | 1.7531x |
| 3 | round_03_bank-conflicts+exposed-load-latency-synchronous-loads | 2 | True | 3.547 | 1.7290x |
| 4 | round_04_exposed-load-latency-synchronous-loads+missing-reuse | 2 | True | 3.07 | 1.9964x |
| 5 | round_05_bank-conflicts+exposed-load-latency-synchronous-loads | 4 | True | 3.09 | 1.9838x |
| 6 | round_06_exposed-load-latency-synchronous-loads | 4 | True | 3.082 | 1.9879x |
| 7 | round_07_uncoalesced-access+unvectorized-loads | 4 | True | 3.076 | 1.9968x |
| 8 | round_08_exposed-load-latency-synchronous-loads | 7 | True | 3.112 | 1.9660x |
| 9 | round_09_exposed-load-latency-synchronous-loads | 7 | True | 3.101 | 1.9809x |
| 10 | round_10_bank-conflicts | 7 | True | 3.099 | 1.9724x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 46,
  "gpu_invocations": 452,
  "cost_usd": 0.15216550000000004,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1114.576689752008,
  "input_tokens": 549990,
  "output_tokens": 194333,
  "reasoning_tokens": 139076,
  "reasoning_tokens_reported_responses": 46,
  "reasoning_tokens_missing_responses": 0
}
```
