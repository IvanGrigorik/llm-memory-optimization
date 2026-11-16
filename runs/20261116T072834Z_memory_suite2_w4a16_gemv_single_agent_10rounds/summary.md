# Optimization result

Benchmark: memory_w4a16_gemv
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.2908

Best: round_10_uncoalesced-access+missing-reuse+exposed-load-latency-synchronous-loads+producer-consumer-conflicts+bank-conflicts at 18.9531x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 10.34 | 1.0000x |
| 1 | round_01_uncoalesced-access+missing-reuse+unvectorized-loads+exposed-load-latency-synchronous-loads | - | True | 0.6929 | 14.9200x |
| 2 | round_02_bank-conflicts+exposed-load-latency-synchronous-loads+producer-consumer-conflicts+uncoalesced-access+missing-reuse | - | True | 0.6267 | 16.5582x |
| 3 | round_03_missing-reuse+uncoalesced-access+bank-conflicts+exposed-load-latency-synchronous-loads | - | True | 0.6144 | 16.8683x |
| 4 | round_04_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+missing-reuse+uncoalesced-access+bank-conflicts | - | True | 0.6371 | 16.2319x |
| 5 | round_05_missing-reuse+exposed-load-latency-synchronous-loads+uncoalesced-access+producer-consumer-conflicts+bank-conflicts | - | True | 0.5958 | 17.4004x |
| 6 | round_06_exposed-load-latency-synchronous-loads+missing-reuse+uncoalesced-access+producer-consumer-conflicts+bank-conflicts | - | True | 0.5703 | 18.1322x |
| 7 | round_07_missing-reuse+exposed-load-latency-synchronous-loads+uncoalesced-access+producer-consumer-conflicts+bank-conflicts | - | True | 0.6072 | 17.0699x |
| 8 | round_08_missing-reuse+producer-consumer-conflicts+exposed-load-latency-synchronous-loads+uncoalesced-access+bank-conflicts | - | True | 0.6011 | 17.2557x |
| 9 | round_09_uncoalesced-access+missing-reuse+exposed-load-latency-synchronous-loads+producer-consumer-conflicts+bank-conflicts | - | True | 0.5478 | 18.9481x |
| 10 | round_10_uncoalesced-access+missing-reuse+exposed-load-latency-synchronous-loads+producer-consumer-conflicts+bank-conflicts | - | True | 0.5468 | 18.9531x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 14,
  "gpu_invocations": 490,
  "cost_usd": 0.29075081,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 2186.955811895983,
  "input_tokens": 2205796,
  "output_tokens": 253683,
  "reasoning_tokens": 211581,
  "reasoning_tokens_reported_responses": 14,
  "reasoning_tokens_missing_responses": 0
}
```
