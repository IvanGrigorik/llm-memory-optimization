# Optimization result

Benchmark: memory_w4a16_gemm_m64
Status: complete
Reason: Completed all 20 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.3018

Best: round_12_replace-warp-specialized-producer-consumer-with-all-thread-c at 77.7206x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 5.404 | 1.0000x |
| 1 | round_01_repack-int4-weights-for-coalesced-vector-loads-dequantize-i | 0 | True | 0.1085 | 46.8822x |
| 2 | round_02_split-k-parallelism-split-4096-into-s-chunks-so-grid-grows | 1 | True | 0.08882 | 60.5017x |
| 3 | round_03_double-buffered-cp-async-software-pipeline-overlapping-next | 2 | True | 0.0768 | 68.9598x |
| 4 | round_04_repack-packed-w-and-packed-s-in-k-major-tile-order-so-blocks | 3 | True | 0.0768 | 70.1706x |
| 5 | round_05_halve-bk-to-32-double-buffer-bs-and-add-launch-bounds | 4 | True | 0.09216 | 55.0061x |
| 6 | round_06_warp-specialized-producer-consumer-pipeline-dedicate-warps | 5 | False | - | - |
| 7 | round_07_cudaforge-repair | 6 | False | - | - |
| 8 | round_08_cudaforge-repair | 7 | False | - | - |
| 9 | round_09_cudaforge-repair | 8 | True | 0.09216 | 58.3490x |
| 10 | round_10_direct-mma-sync-m16n8k16-with-a-fragment-reuse-across-n-tile | 9 | False | - | - |
| 11 | round_11_cudaforge-repair | 10 | True | 0.07672 | 69.4544x |
| 12 | round_12_replace-warp-specialized-producer-consumer-with-all-thread-c | 11 | True | 0.06963 | 77.7206x |
| 13 | round_13_software-pipeline-b-weight-fetch-prefetch-next-stage-s-pack | 12 | True | 0.06866 | 77.3116x |
| 14 | round_14_dequantize-int4-weights-directly-into-mma-b-registers-from-a | 13 | True | 0.08141 | 62.0776x |
| 15 | round_15_software-pipeline-the-packed-weight-and-scale-loads-in-regis | 14 | True | 0.07987 | 67.2564x |
| 16 | round_16_retile-to-bn-64-with-256-threads-one-n8-fragment-per-warp | 15 | True | 0.08203 | 65.5364x |
| 17 | round_17_deepen-software-pipeline-to-three-cp-async-stages-with-wait | 16 | True | 0.08294 | 61.0392x |
| 18 | round_18_replace-padded-a-with-xor-swizzled-layout-enabling-a-4-stag | 17 | True | 0.07987 | 67.6282x |
| 19 | round_19_widen-warp-n-tile-to-32-columns-4-b-fragments-so-each-ldma | 18 | True | 0.07869 | 68.5937x |
| 20 | round_20_double-warps-per-block-to-8-256-threads-frags-2-halving | 19 | True | 0.07475 | 72.1941x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 40,
  "gpu_invocations": 281,
  "cost_usd": 0.301771596,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 5928.839757412003,
  "input_tokens": 231498,
  "output_tokens": 949268,
  "reasoning_tokens": 855663,
  "reasoning_tokens_reported_responses": 40,
  "reasoning_tokens_missing_responses": 0
}
```
