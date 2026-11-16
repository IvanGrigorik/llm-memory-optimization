# Optimization result

Benchmark: memory_paged_attention
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.2344

Best: round_10_exposed-load-latency-synchronous-loads+unvectorized-loads+missing-reuse+uncoalesced-access at 4.2386x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 10.28 | 1.0000x |
| 1 | round_01_unvectorized-loads+missing-reuse+exposed-load-latency-synchronous-loads+uncoalesced-access | - | True | 2.867 | 3.5958x |
| 2 | round_02_missing-reuse+unvectorized-loads+uncoalesced-access+exposed-load-latency-synchronous-loads | - | True | 2.817 | 3.6749x |
| 3 | round_03_unvectorized-loads+missing-reuse+uncoalesced-access+exposed-load-latency-synchronous-loads | - | True | 2.768 | 4.0174x |
| 4 | round_04_exposed-load-latency-synchronous-loads+unvectorized-loads+missing-reuse+uncoalesced-access | - | True | 2.856 | 3.9185x |
| 5 | round_05_exposed-load-latency-synchronous-loads+unvectorized-loads+missing-reuse+uncoalesced-access | - | True | 2.74 | 3.9803x |
| 6 | round_06_exposed-load-latency-synchronous-loads+unvectorized-loads+missing-reuse+uncoalesced-access | - | True | 2.601 | 4.2086x |
| 7 | round_07_exposed-load-latency-synchronous-loads+unvectorized-loads+missing-reuse+uncoalesced-access | - | True | 2.606 | 4.1816x |
| 8 | round_08_exposed-load-latency-synchronous-loads+unvectorized-loads+missing-reuse+uncoalesced-access | - | True | 2.665 | 4.1907x |
| 9 | round_09_exposed-load-latency-synchronous-loads+unvectorized-loads+missing-reuse+uncoalesced-access | - | True | 2.601 | 4.1453x |
| 10 | round_10_exposed-load-latency-synchronous-loads+unvectorized-loads+missing-reuse+uncoalesced-access | - | True | 2.6 | 4.2386x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 16,
  "gpu_invocations": 464,
  "cost_usd": 0.23437474199999997,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 4795.623172316002,
  "input_tokens": 1845210,
  "output_tokens": 182123,
  "reasoning_tokens": 134008,
  "reasoning_tokens_reported_responses": 16,
  "reasoning_tokens_missing_responses": 0
}
```
