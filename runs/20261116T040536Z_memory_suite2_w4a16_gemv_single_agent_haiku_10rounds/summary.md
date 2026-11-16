# Optimization result

Benchmark: memory_w4a16_gemv
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1221

Best: round_10_exposed-load-latency-synchronous-loads+missing-reuse+unvectorized-loads at 18.2955x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 10.13 | 1.0000x |
| 1 | round_01_uncoalesced-access+missing-reuse+unvectorized-loads | - | True | 0.6019 | 16.8352x |
| 2 | round_02_exposed-load-latency-synchronous-loads | - | True | 1.054 | 9.6555x |
| 3 | round_03_exposed-load-latency-synchronous-loads+missing-reuse+unvectorized-loads | - | True | 0.5816 | 17.7368x |
| 4 | round_04_exposed-load-latency-synchronous-loads+missing-reuse+unvectorized-loads | - | True | 0.5929 | 17.1310x |
| 5 | round_05_exposed-load-latency-synchronous-loads+missing-reuse+unvectorized-loads | - | True | 0.5664 | 18.2189x |
| 6 | round_06_exposed-load-latency-synchronous-loads+missing-reuse+unvectorized-loads | - | True | 0.574 | 18.0272x |
| 7 | round_07_exposed-load-latency-synchronous-loads+missing-reuse+unvectorized-loads | - | True | 0.5704 | 18.0072x |
| 8 | round_08_exposed-load-latency-synchronous-loads+missing-reuse+unvectorized-loads | - | True | 0.5681 | 17.9667x |
| 9 | round_09_exposed-load-latency-synchronous-loads+missing-reuse+unvectorized-loads | - | True | 0.567 | 18.0644x |
| 10 | round_10_exposed-load-latency-synchronous-loads+missing-reuse+unvectorized-loads | - | True | 0.567 | 18.2955x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 12,
  "gpu_invocations": 452,
  "cost_usd": 0.1221061,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 523.1202004000079,
  "input_tokens": 873491,
  "output_tokens": 69514,
  "reasoning_tokens": 43443,
  "reasoning_tokens_reported_responses": 12,
  "reasoning_tokens_missing_responses": 0
}
```
