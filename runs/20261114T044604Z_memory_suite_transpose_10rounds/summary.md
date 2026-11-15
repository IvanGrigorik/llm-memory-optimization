# Optimization result

Benchmark: memory_transpose
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.3521

Best: round_01_uncoalesced-access+unvectorized-loads+bank-conflicts at 2.1791x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 1.47 | 1.0000x |
| 1 | round_01_uncoalesced-access+unvectorized-loads+bank-conflicts | 0 | True | 0.6748 | 2.1791x |
| 2 | round_02_exposed-load-latency-synchronous-loads+bank-conflicts | 1 | True | 0.6901 | 2.1308x |
| 3 | round_03_bank-conflicts+exposed-load-latency-synchronous-loads | 1 | True | 0.6817 | 2.1570x |
| 4 | round_04_missing-reuse+exposed-load-latency-synchronous-loads | 1 | True | 0.7083 | 2.0762x |
| 5 | round_05_producer-consumer-conflicts+exposed-load-latency-synchronous-loads | 1 | True | 0.7281 | 2.0197x |
| 6 | round_06_missing-reuse+exposed-load-latency-synchronous-loads+bank-conflicts | 1 | True | 0.6769 | 2.1725x |
| 7 | round_07_uncoalesced-access+bank-conflicts+exposed-load-latency-synchronous-loads | 1 | True | 0.6779 | 2.1692x |
| 8 | round_08_exposed-load-latency-synchronous-loads+bank-conflicts | 1 | True | 0.678 | 2.1688x |
| 9 | round_09_exposed-load-latency-synchronous-loads+bank-conflicts | 1 | True | 0.6825 | 2.1546x |
| 10 | round_10_uncoalesced-access+bank-conflicts+exposed-load-latency-synchronous-loads | 1 | True | 0.683 | 2.1529x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 88,
  "gpu_invocations": 476,
  "cost_usd": 0.3520828359999999,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 4064.7450056719827,
  "input_tokens": 1918001,
  "output_tokens": 558227,
  "reasoning_tokens": 519387,
  "reasoning_tokens_reported_responses": 88,
  "reasoning_tokens_missing_responses": 0
}
```
