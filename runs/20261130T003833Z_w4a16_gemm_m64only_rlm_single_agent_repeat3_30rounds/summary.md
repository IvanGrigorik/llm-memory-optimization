# Optimization result

Benchmark: memory_w4a16_gemm_m64
Status: complete
Reason: Completed all 30 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.9317

Best: round_09_bank-conflicts+missing-reuse+exposed-load-latency-synchronous-loads at 63.7350x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 5.369 | 1.0000x |
| 1 | round_01_uncoalesced-access+missing-reuse+unvectorized-loads+global-atomics-and-cross-block-exchange | - | True | 0.1884 | 27.1254x |
| 2 | round_02_exposed-load-latency-synchronous-loads+missing-reuse | - | True | 0.1853 | 27.4366x |
| 3 | round_03_missing-reuse+bank-conflicts+exposed-load-latency-synchronous-loads | - | True | 0.17 | 31.9148x |
| 4 | round_04_exposed-load-latency-synchronous-loads+missing-reuse+unvectorized-loads | - | True | 0.2053 | 24.7110x |
| 5 | round_05_over-wide-data-types+missing-reuse+bank-conflicts+global-atomics-and-cross-block-exchange | - | False | - | - |
| 6 | round_06_over-wide-data-types+missing-reuse+bank-conflicts+global-atomics-and-cross-block-exchange | - | False | - | - |
| 7 | round_07_over-wide-data-types+missing-reuse+bank-conflicts+global-atomics-and-cross-block-exchange | - | True | 0.09114 | 59.0792x |
| 8 | round_08_bank-conflicts+exposed-load-latency-synchronous-loads+over-wide-data-types | - | True | 0.09421 | 57.1848x |
| 9 | round_09_bank-conflicts+missing-reuse+exposed-load-latency-synchronous-loads | - | True | 0.08501 | 63.7350x |
| 10 | round_10_unfused-kernels-intermediate-round-trips-dram+global-atomics-and-cross-block-exchange+missing-reuse | - | True | 0.09216 | 58.7490x |
| 11 | round_11_missing-reuse+bank-conflicts+over-wide-data-types | - | True | 0.08795 | 60.9603x |
| 12 | round_12_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | - | True | 0.09626 | 54.1489x |
| 13 | round_13_exposed-load-latency-synchronous-loads+producer-consumer-conflicts | - | True | 0.1078 | 50.1297x |
| 14 | round_14_exposed-load-latency-synchronous-loads+bank-conflicts+missing-reuse | - | True | 0.1173 | 43.2659x |
| 15 | round_15_exposed-load-latency-synchronous-loads+bank-conflicts+over-wide-data-types | - | True | 0.09114 | 57.4993x |
| 16 | round_16_global-atomics-and-cross-block-exchange+exposed-load-latency-synchronous-loads | - | True | 0.08542 | 60.3739x |
| 17 | round_17_unfused-kernels-intermediate-round-trips-dram+global-atomics-and-cross-block-exchange | - | True | 0.08806 | 61.3256x |
| 18 | round_18_exposed-load-latency-synchronous-loads+producer-consumer-conflicts+bank-conflicts | - | True | 0.09523 | 53.4355x |
| 19 | round_19_unfused-kernels-intermediate-round-trips-dram+missing-reuse | - | True | 0.08806 | 61.5016x |
| 20 | round_20_over-wide-data-types+unvectorized-loads+bank-conflicts | - | True | 0.09523 | 57.0583x |
| 21 | round_21_global-atomics-and-cross-block-exchange+exposed-load-latency-synchronous-loads | - | True | 0.09378 | 58.0215x |
| 22 | round_22_exposed-load-latency-synchronous-loads+bank-conflicts | - | True | 0.08552 | 59.3547x |
| 23 | round_23_global-atomics-and-cross-block-exchange+missing-reuse | - | True | 0.08611 | 63.1735x |
| 24 | round_24_exposed-load-latency-synchronous-loads+unvectorized-loads | - | True | 0.0863 | 62.9316x |
| 25 | round_25_global-atomics-and-cross-block-exchange+unfused-kernels-intermediate-round-trips-dram+exposed-load-latency-synchronous-loads | - | True | 0.08909 | 57.1149x |
| 26 | round_26_exposed-load-latency-synchronous-loads+bank-conflicts | - | True | 0.09354 | 54.3880x |
| 27 | round_27_unfused-kernels-intermediate-round-trips-dram+unvectorized-loads | - | True | 0.08602 | 63.2485x |
| 28 | round_28_missing-reuse+bank-conflicts+exposed-load-latency-synchronous-loads | - | True | 0.09933 | 51.4122x |
| 29 | round_29_over-wide-data-types+bank-conflicts+exposed-load-latency-synchronous-loads | - | True | 0.09523 | 57.0820x |
| 30 | round_30_global-atomics-and-cross-block-exchange+unfused-kernels-intermediate-round-trips-dram+over-wide-data-types | - | True | 0.08808 | 61.7911x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 93,
  "gpu_invocations": 480,
  "cost_usd": 0.9316926640000002,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 3996.3463557769937,
  "input_tokens": 7681730,
  "output_tokens": 608446,
  "reasoning_tokens": 507902,
  "reasoning_tokens_reported_responses": 93,
  "reasoning_tokens_missing_responses": 0
}
```
