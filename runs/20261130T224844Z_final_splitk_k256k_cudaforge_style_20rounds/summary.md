# Optimization result

Benchmark: gemm_splitk_k256k
Status: complete
Reason: Completed all 20 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.2266

Best: round_02_shrink-shared-memory-footprint-so-two-256-thread-blocks-fit at 9.7785x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 38.82 | 1.0000x |
| 1 | round_01_multi-stage-cp-async-double-triple-buffered-shared-memory-pi | 0 | True | 6.197 | 6.2584x |
| 2 | round_02_shrink-shared-memory-footprint-so-two-256-thread-blocks-fit | 1 | True | 3.975 | 9.7785x |
| 3 | round_03_restructure-to-512-thread-blocks-with-16-warps-and-32x32-war | 2 | True | 8.208 | 4.7292x |
| 4 | round_04_pad-shared-tiles-a-leading-dimension-40-half-b-row-stride | 3 | True | 7.599 | 5.1047x |
| 5 | round_05_enlarge-block-tile-to-256x128-use-1024-threads-and-split-k | 4 | True | 6.626 | 5.8533x |
| 6 | round_06_use-a-single-barrier-cp-async-software-pipeline-issue-the-n | 5 | True | 4.153 | 9.3361x |
| 7 | round_07_deepen-the-cp-async-pipeline-to-five-stages-by-halving-bk-to | 6 | True | 5.395 | 7.1960x |
| 8 | round_08_use-512-thread-128x128-blocks-with-a-4-stage-48-kb-pipeline | 7 | True | 8.116 | 4.7909x |
| 9 | round_09_increase-k-tile-depth-to-bk-32-with-two-wmma-k-steps-per-sta | 8 | True | 6.743 | 5.7669x |
| 10 | round_10_retile-to-256x128-cta-with-1024-threads-bk-16-four-stage-c | 9 | True | 7.508 | 5.1820x |
| 11 | round_11_increase-cp-async-pipeline-depth-from-4-to-5-stages-92-kb-s | 10 | True | 7.881 | 4.9321x |
| 12 | round_12_increase-per-stage-k-depth-to-32-and-reduce-stages-to-3-to-f | 11 | True | 4.167 | 9.3286x |
| 13 | round_13_shrink-tile-to-128x128-with-512-threads-2-stage-swizzled-sm | 12 | False | - | - |
| 14 | round_14_cudaforge-repair | 13 | True | 19.66 | 1.9713x |
| 15 | round_15_deepen-pipeline-to-4-stages-by-setting-bk-16-keeping-3-bloc | 14 | True | 20.47 | 1.8926x |
| 16 | round_16_double-bk-to-32-and-use-2-stage-cp-async-double-buffering-p | 15 | True | 19.39 | 1.9992x |
| 17 | round_17_enlarge-tile-to-128x256-with-1024-threads-halving-a-tile-re | 16 | False | - | - |
| 18 | round_18_cudaforge-repair | 17 | True | 5.517 | 7.0454x |
| 19 | round_19_merge-adjacent-b-n-fragments-into-one-ldmatrix-x4-trans-hal | 18 | True | 5.037 | 7.7216x |
| 20 | round_20_deepen-the-cp-async-pipeline-to-4-stages-using-available-sha | 19 | True | 5.491 | 7.0889x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 40,
  "gpu_invocations": 444,
  "cost_usd": 0.226597952,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 4685.563845776982,
  "input_tokens": 142951,
  "output_tokens": 723091,
  "reasoning_tokens": 669767,
  "reasoning_tokens_reported_responses": 40,
  "reasoning_tokens_missing_responses": 0
}
```
