# Optimization result

Benchmark: memory_w4a16_gemm
Status: running
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $1.0124

Best: round_18_missing-reuse+exposed-load-latency-synchronous-loads+bank-conflicts+uncoalesced-access+unvectorized-loads at 18.6354x vs baseline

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
| 11 | round_11_exposed-load-latency-synchronous-loads+missing-reuse+bank-conflicts+uncoalesced-access+unvectorized-loads | - | True | 0.05427 | 15.9364x |
| 12 | round_12_missing-reuse+exposed-load-latency-synchronous-loads+uncoalesced-access+bank-conflicts+unvectorized-loads | - | True | 0.04506 | 15.1579x |
| 13 | round_13_missing-reuse+exposed-load-latency-synchronous-loads+uncoalesced-access+bank-conflicts+unvectorized-loads | - | True | 0.04506 | 15.9802x |
| 14 | round_14_exposed-load-latency-synchronous-loads+missing-reuse+bank-conflicts+uncoalesced-access+unvectorized-loads | - | True | 0.05126 | 17.2055x |
| 15 | round_15_exposed-load-latency-synchronous-loads+missing-reuse+bank-conflicts+uncoalesced-access+unvectorized-loads | - | True | 0.04506 | 16.7122x |
| 16 | round_16_missing-reuse+exposed-load-latency-synchronous-loads+bank-conflicts+uncoalesced-access+unvectorized-loads | - | True | 0.04421 | 16.5712x |
| 17 | round_17_exposed-load-latency-synchronous-loads+missing-reuse+bank-conflicts+uncoalesced-access+unvectorized-loads | - | True | 0.04506 | 18.1602x |
| 18 | round_18_missing-reuse+exposed-load-latency-synchronous-loads+bank-conflicts+uncoalesced-access+unvectorized-loads | - | True | 0.04456 | 18.6354x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 109,
  "gpu_invocations": 1100,
  "cost_usd": 1.0123816500000002,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 6686.3227206870215,
  "input_tokens": 7941972,
  "output_tokens": 796151,
  "reasoning_tokens": 679650,
  "reasoning_tokens_reported_responses": 108,
  "reasoning_tokens_missing_responses": 0
}
```
