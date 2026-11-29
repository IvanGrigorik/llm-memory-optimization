# Optimization result

Benchmark: memory_w4a16_gemm_m64
Status: complete
Reason: Completed all 30 optimization rounds
Mode: profiler_guided
Estimated model cost: $1.7108

Best: round_27_bank-conflicts+missing-reuse+uncoalesced-access+exposed-load-latency-synchronous-loads at 105.8984x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 5.45 | 1.0000x |
| 1 | round_01_missing-reuse+uncoalesced-access+bank-conflicts+unvectorized-loads | - | False | - | - |
| 2 | round_02_missing-reuse+uncoalesced-access+bank-conflicts+unvectorized-loads | - | True | 0.2744 | 18.6400x |
| 3 | round_03_bank-conflicts+missing-reuse+uncoalesced-access+unvectorized-loads | - | True | 0.2048 | 26.6325x |
| 4 | round_04_missing-reuse+bank-conflicts+uncoalesced-access+exposed-load-latency-synchronous-loads | - | True | 0.2478 | 20.6424x |
| 5 | round_05_exposed-load-latency-synchronous-loads+missing-reuse+bank-conflicts+unvectorized-loads | - | True | 0.1998 | 27.2278x |
| 6 | round_06_over-wide-data-types+missing-reuse+uncoalesced-access+bank-conflicts | - | True | 0.1015 | 53.5035x |
| 7 | round_07_exposed-load-latency-synchronous-loads+over-wide-data-types+missing-reuse+uncoalesced-access | - | True | 0.1045 | 48.7213x |
| 8 | round_08_exposed-load-latency-synchronous-loads+over-wide-data-types+missing-reuse+bank-conflicts | - | True | 0.1014 | 53.9950x |
| 9 | round_09_exposed-load-latency-synchronous-loads+over-wide-data-types+missing-reuse+bank-conflicts | - | True | 0.09563 | 57.0400x |
| 10 | round_10_exposed-load-latency-synchronous-loads+over-wide-data-types+missing-reuse+bank-conflicts | - | True | 0.0983 | 55.4896x |
| 11 | round_11_missing-reuse+bank-conflicts+uncoalesced-access+exposed-load-latency-synchronous-loads | - | True | 0.09114 | 55.9494x |
| 12 | round_12_exposed-load-latency-synchronous-loads+missing-reuse+bank-conflicts+uncoalesced-access | - | True | 0.1096 | 49.7966x |
| 13 | round_13_over-wide-data-types+missing-reuse+bank-conflicts+uncoalesced-access | - | False | - | - |
| 14 | round_14_over-wide-data-types+missing-reuse+bank-conflicts+uncoalesced-access | - | True | 0.07024 | 76.9604x |
| 15 | round_15_exposed-load-latency-synchronous-loads+missing-reuse+uncoalesced-access+bank-conflicts | - | True | 0.06656 | 82.1315x |
| 16 | round_16_exposed-load-latency-synchronous-loads+missing-reuse+uncoalesced-access+bank-conflicts | - | True | 0.0768 | 71.2267x |
| 17 | round_17_exposed-load-latency-synchronous-loads+missing-reuse+uncoalesced-access+bank-conflicts | - | True | 0.07373 | 74.1732x |
| 18 | round_18_missing-reuse+exposed-load-latency-synchronous-loads+uncoalesced-access+bank-conflicts | - | True | 0.05222 | 104.8235x |
| 19 | round_19_exposed-load-latency-synchronous-loads+missing-reuse+uncoalesced-access+bank-conflicts | - | True | 0.06042 | 89.2362x |
| 20 | round_20_missing-reuse+bank-conflicts+uncoalesced-access+exposed-load-latency-synchronous-loads | - | True | 0.05666 | 89.8458x |
| 21 | round_21_bank-conflicts+missing-reuse+uncoalesced-access+exposed-load-latency-synchronous-loads | - | False | - | - |
| 22 | round_22_bank-conflicts+missing-reuse+uncoalesced-access+exposed-load-latency-synchronous-loads | - | True | 0.05325 | 102.3269x |
| 23 | round_23_bank-conflicts+missing-reuse+uncoalesced-access+exposed-load-latency-synchronous-loads | - | True | 0.05632 | 90.6662x |
| 24 | round_24_bank-conflicts+missing-reuse+uncoalesced-access+exposed-load-latency-synchronous-loads | - | True | 0.05222 | 104.7862x |
| 25 | round_25_exposed-load-latency-synchronous-loads+bank-conflicts+missing-reuse+uncoalesced-access | - | True | 0.05427 | 93.8122x |
| 26 | round_26_bank-conflicts+exposed-load-latency-synchronous-loads+missing-reuse+uncoalesced-access | - | True | 0.05734 | 94.7054x |
| 27 | round_27_bank-conflicts+missing-reuse+uncoalesced-access+exposed-load-latency-synchronous-loads | - | True | 0.0512 | 105.8984x |
| 28 | round_28_bank-conflicts+missing-reuse+uncoalesced-access+exposed-load-latency-synchronous-loads | - | True | 0.05365 | 102.0051x |
| 29 | round_29_exposed-load-latency-synchronous-loads+bank-conflicts+missing-reuse+uncoalesced-access | - | True | 0.06246 | 86.9762x |
| 30 | round_30_exposed-load-latency-synchronous-loads+bank-conflicts+missing-reuse+uncoalesced-access | - | True | 0.06254 | 81.6523x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 144,
  "gpu_invocations": 543,
  "cost_usd": 1.7108438200000002,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 7221.675838960997,
  "input_tokens": 14005490,
  "output_tokens": 1150700,
  "reasoning_tokens": 984690,
  "reasoning_tokens_reported_responses": 144,
  "reasoning_tokens_missing_responses": 0
}
```
