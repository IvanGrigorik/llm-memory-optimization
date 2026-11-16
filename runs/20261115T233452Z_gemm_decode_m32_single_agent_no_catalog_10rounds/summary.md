# Optimization result

Benchmark: gemm_decode_m32
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1475

Best: round_07_32x64-warp-tiles+padded-shared-strides+cp-async-4-stage-pipeline+32x128-tile-2-blocks-per-sm at 1.5483x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 0.8344 | 1.0000x |
| 1 | round_01_cp-async-multi-stage-pipeline+16-byte-vectorized-global-loads+4-blocks-per-sm-full-residency+shared-memory-staged-float4-epilogue | - | True | 0.583 | 1.4753x |
| 2 | round_02_32x128-tile-for-256b-dram-bursts+cp-async-4-stage-pipeline+8-warps-per-block-16x32-tiles+shared-memory-staged-float4-epilogue | - | True | 0.5704 | 1.4261x |
| 3 | round_03_l2-256b-prefetch-on-b-copies+exact-pipeline-drain-no-tail-reloads+cp-async-4-stage-pipeline+4-independent-blocks-per-sm | - | True | 0.5796 | 1.4028x |
| 4 | round_04_8-warps-per-block-32-warps-per-sm+cp-async-4-stage-pipeline+4-blocks-per-sm-full-residency+exact-pipeline-drain | - | True | 0.5939 | 1.3690x |
| 5 | round_05_32x32-warp-tiles-cut-ldmatrix-per-mma+cp-async-4-stage-pipeline+32x128-tile-2-blocks-per-sm+exact-pipeline-drain | - | True | 0.5573 | 1.5219x |
| 6 | round_06_padded-shared-strides+32x32-warp-tiles+cp-async-4-stage-pipeline+32x128-tile-2-blocks-per-sm | - | True | 0.5406 | 1.5115x |
| 7 | round_07_32x64-warp-tiles+padded-shared-strides+cp-async-4-stage-pipeline+32x128-tile-2-blocks-per-sm | - | True | 0.541 | 1.5483x |
| 8 | round_08_bk-64-halves-barrier-count+padded-shared-strides+32x32-warp-tiles+32x128-tile-2-blocks-per-sm | - | True | 0.5397 | 1.5081x |
| 9 | round_09_448-blocks-3-4-per-sm+padded-shared-and-staging-strides+32x32-warp-tiles+cp-async-3-stage-pipeline | - | True | 0.5437 | 1.4952x |
| 10 | round_10_padded-shared-strides+32x32-warp-tiles+cp-async-4-stage-pipeline+padded-fp32-staging-epilogue | - | True | 0.5396 | 1.5066x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 12,
  "gpu_invocations": 322,
  "cost_usd": 0.14745913,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1054.7350957089948,
  "input_tokens": 1084289,
  "output_tokens": 140132,
  "reasoning_tokens": 113059,
  "reasoning_tokens_reported_responses": 12,
  "reasoning_tokens_missing_responses": 0
}
```
