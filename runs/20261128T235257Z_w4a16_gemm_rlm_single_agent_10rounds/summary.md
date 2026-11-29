# Optimization result

Benchmark: memory_w4a16_gemm
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.7708

Best: round_10_exposed-load-latency-synchronous-loads+bank-conflicts+uncoalesced-access+missing-reuse+unvectorized-loads at 15.0739x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 0.1812 | 1.0000x |
| 1 | round_01_uncoalesced-access+bank-conflicts+unvectorized-loads+missing-reuse | - | True | 0.1618 | 5.4029x |
| 2 | round_02_missing-reuse+uncoalesced-access+bank-conflicts+unvectorized-loads | - | False | - | - |
| 3 | round_03_missing-reuse+uncoalesced-access+bank-conflicts+unvectorized-loads | - | True | 0.07683 | 10.1982x |
| 4 | round_04_bank-conflicts+uncoalesced-access+exposed-load-latency-synchronous-loads+missing-reuse+unvectorized-loads | - | False | - | - |
| 5 | round_05_bank-conflicts+uncoalesced-access+exposed-load-latency-synchronous-loads+missing-reuse+unvectorized-loads | - | True | 0.05222 | 13.7149x |
| 6 | round_06_bank-conflicts+uncoalesced-access+exposed-load-latency-synchronous-loads+missing-reuse+unvectorized-loads | - | True | 0.05819 | 13.7196x |
| 7 | round_07_exposed-load-latency-synchronous-loads+bank-conflicts+uncoalesced-access+missing-reuse+unvectorized-loads | - | True | 0.06246 | 13.2556x |
| 8 | round_08_exposed-load-latency-synchronous-loads+bank-conflicts+uncoalesced-access+missing-reuse+unvectorized-loads | - | True | 0.05427 | 13.3417x |
| 9 | round_09_exposed-load-latency-synchronous-loads+bank-conflicts+uncoalesced-access+missing-reuse+unvectorized-loads | - | True | 0.04915 | 13.7390x |
| 10 | round_10_exposed-load-latency-synchronous-loads+bank-conflicts+uncoalesced-access+missing-reuse+unvectorized-loads | - | True | 0.05325 | 15.0739x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 75,
  "gpu_invocations": 678,
  "cost_usd": 0.7708139040000002,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 5036.180725669023,
  "input_tokens": 6190263,
  "output_tokens": 558395,
  "reasoning_tokens": 468251,
  "reasoning_tokens_reported_responses": 75,
  "reasoning_tokens_missing_responses": 0
}
```
