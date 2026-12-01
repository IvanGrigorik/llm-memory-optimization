# Optimization result

Benchmark: gemm_decode_m1
Status: complete
Reason: Completed all 20 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1620

Best: round_05_split-the-k-reduction-across-4-blocks-per-column-tile-grid at 1.5292x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 0.7823 | 1.0000x |
| 1 | round_01_replace-wmma-tiling-with-an-m-1-split-k-gemv-512-threads | 0 | True | 0.5488 | 1.4235x |
| 2 | round_02_vectorize-b-reads-to-128-bit-float4-8-fp16-per-thread-an | 1 | True | 0.541 | 1.4499x |
| 3 | round_03_replace-the-64x65-float-partial-shared-buffer-with-warp-shuf | 2 | True | 0.5386 | 1.4545x |
| 4 | round_04_use-256-thread-blocks-with-6-blocks-sm-by-removing-shared-me | 3 | True | 0.5323 | 1.4732x |
| 5 | round_05_split-the-k-reduction-across-4-blocks-per-column-tile-grid | 4 | True | 0.5344 | 1.5292x |
| 6 | round_06_widen-each-block-s-contiguous-read-per-b-row-from-128-b-to-5 | 5 | True | 0.546 | 1.4321x |
| 7 | round_07_increase-per-warp-memory-level-parallelism-by-unrolling-the | 6 | True | 0.5345 | 1.4631x |
| 8 | round_08_widen-b-loads-from-64-bit-uint2-to-128-bit-uint4-8-halfs | 7 | True | 0.5335 | 1.4644x |
| 9 | round_09_raise-occupancy-memory-level-parallelism-by-cutting-live-reg | 8 | True | 0.546 | 1.4342x |
| 10 | round_10_register-double-buffered-prefetch-issue-the-next-iteration | 9 | True | 0.5345 | 1.4616x |
| 11 | round_11_reduce-register-pressure-below-64-thread-to-double-occupancy | 10 | False | - | - |
| 12 | round_12_cudaforge-repair | 11 | True | 0.5405 | 1.4454x |
| 13 | round_13_raise-k-splits-from-8-to-32-so-the-trailing-partial-wave-hol | 12 | True | 0.5335 | 1.4674x |
| 14 | round_14_retile-to-2048-column-blocks-where-all-warps-load-adjacent-c | 13 | True | 0.5459 | 1.4331x |
| 15 | round_15_use-128-bit-b-loads-with-eight-fp32-accumulators-per-thread | 14 | True | 0.5386 | 1.4531x |
| 16 | round_16_reduce-k-splits-from-64-to-16-cutting-atomicadd-operations | 15 | True | 0.5363 | 1.4560x |
| 17 | round_17_raise-grid-occupancy-to-fill-all-142-sms-increase-k-splits | 16 | True | 0.5374 | 1.4545x |
| 18 | round_18_halve-bn-to-2048-to-double-grid-blocks-to-448-filling-three | 17 | True | 0.5458 | 1.4332x |
| 19 | round_19_use-16-byte-vectorized-b-loads-and-double-the-n-tile-to-4096 | 18 | True | 0.5386 | 1.4550x |
| 20 | round_20_double-per-thread-ilp-each-thread-computes-16-columns-issu | 19 | True | 0.555 | 1.4096x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 40,
  "gpu_invocations": 468,
  "cost_usd": 0.16203271000000002,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 3520.529243598983,
  "input_tokens": 102524,
  "output_tokens": 516957,
  "reasoning_tokens": 485887,
  "reasoning_tokens_reported_responses": 40,
  "reasoning_tokens_missing_responses": 0
}
```
