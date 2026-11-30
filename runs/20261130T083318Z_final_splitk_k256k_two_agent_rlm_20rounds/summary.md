# Optimization result

Benchmark: gemm_splitk_k256k
Status: complete
Reason: Completed all 20 optimization rounds
Mode: profiler_guided
Estimated model cost: $1.6069

Best: round_07_register-pressure-single-buffered-fragments-no-prefetch+fragment-load-recycling-to-hide-ldmatrix-latency+spill-elimination-local-memory-traffic at 13.1266x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 38.83 | 1.0000x |
| 1 | round_01_exposed-load-latency-synchronous-loads+bank-conflicts+unvectorized-loads+tile-scale-up-to-128x64-with-3-stage-cp-async | 0 | True | 6.645 | 5.8540x |
| 2 | round_02_l2-traffic-limited-tile-enlargement-128x128-split-k-2+higher-warp-level-parallelism-16-warps-sm+producer-consumer-conflicts+bank-conflicts | 1 | True | 6.646 | 5.8443x |
| 3 | round_03_missing-reuse+warp-tile-32x64-register-blocking+producer-consumer-conflicts+bank-conflicts | 2 | True | 5.19 | 7.4871x |
| 4 | round_04_software-pipelined-fragment-loads-ldmatrix-prefetch+address-hoisting-with-stage-unrolled-k-loop+producer-consumer-conflicts | 3 | True | 5.111 | 7.6150x |
| 5 | round_05_register-pressure-relief-32x32-warp-tiles-over-32-warps+warp-count-increase-to-8-warps-per-scheduler+producer-consumer-conflicts | 4 | True | 5.828 | 6.6628x |
| 6 | round_06_producer-consumer-conflicts+fewer-block-wide-barriers-bk-64-load-before-compute+chunk-major-unpadded-shared-a-ldm-16 | 4 | True | 4.414 | 8.8012x |
| 7 | round_07_register-pressure-single-buffered-fragments-no-prefetch+fragment-load-recycling-to-hide-ldmatrix-latency+spill-elimination-local-memory-traffic | 6 | True | 2.961 | 13.1266x |
| 8 | round_08_spill-elimination-local-memory-traffic+coalesced-cp-async-shared-stores-a-unit-remap+register-pressure-two-pass-bf-2-fragments | 7 | True | 5.905 | 6.5737x |
| 9 | round_09_register-budget-relief-256-threads-with-64x64-warp-tiles+spill-elimination-local-memory-traffic+fewer-ldmatrix-per-hmma-64x64-register-blocking | 7 | True | 4.938 | 7.8667x |
| 10 | round_10_eliminate-by-reference-state-struct-local-memory-spills+spill-elimination-local-memory-traffic+shared-address-from-base-compile-time-stage-immediates | 7 | True | 3.023 | 12.8282x |
| 11 | round_11_hot-loop-instruction-diet-peeled-tail-no-guards+address-rematerialization-removal+spill-elimination-local-memory-traffic | 10 | True | 3.831 | 10.1267x |
| 12 | round_12_coalesced-cp-async-shared-stores-a-unit-remap+producer-consumer-conflicts+spill-elimination-local-memory-traffic | 7 | True | 3.57 | 10.8750x |
| 13 | round_13_spill-elimination-local-memory-traffic+by-value-copy-state-with-select-clamped-tile-index+address-rematerialization-removal | 7 | True | 4.705 | 8.2496x |
| 14 | round_14_two-resident-blocks-per-sm-barrier-and-copy-overlap+producer-consumer-conflicts+fewer-ldmatrix-per-hmma-32x64-warp-tile-kept-128x128-tile | 7 | True | 5.489 | 7.0773x |
| 15 | round_15_spill-elimination-local-memory-traffic+unsigned-bases-for-cp-async-generic-bases-for-ldmatrix+address-rematerialization-removal | 13 | True | 4.986 | 7.7973x |
| 16 | round_16_producer-consumer-conflicts+three-stage-pipeline-at-bk-32-deeper-overlap+fewer-per-thread-copy-units-1-a-2-b | 7 | True | 3.838 | 10.1094x |
| 17 | round_17_spill-elimination-local-memory-traffic+single-buffered-a-fragment-to-free-8-registers+fragment-load-recycling-to-hide-ldmatrix-latency | 7 | True | 2.973 | 13.0666x |
| 18 | round_18_separate-bases-unsigned-for-cp-async-generic-for-wmma+spill-elimination-local-memory-traffic+address-rematerialization-removal | 13 | True | 3.009 | 12.9107x |
| 19 | round_19_software-pipelined-a-fragment-double-buffer+fragment-load-recycling-to-hide-ldmatrix-latency+register-pressure-bf-2-two-pass-recycling | 18 | True | 2.991 | 12.9784x |
| 20 | round_20_fragment-address-hoisting-to-per-kk-pointers+address-rematerialization-removal+software-pipelined-a-fragment-double-buffer | 19 | True | 4.54 | 8.5509x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 259,
  "gpu_invocations": 521,
  "cost_usd": 1.6068566079999995,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 6013.8195875419915,
  "input_tokens": 13935026,
  "output_tokens": 820490,
  "reasoning_tokens": 648852,
  "reasoning_tokens_reported_responses": 258,
  "reasoning_tokens_missing_responses": 0
}
```
