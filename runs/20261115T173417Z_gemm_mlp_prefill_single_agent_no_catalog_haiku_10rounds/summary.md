# Optimization result

Benchmark: gemm_mlp_prefill
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1448

Best: round_06_256x128-tile-64x64-warp-tiles+bk-64-2-stage-cp-async-pipeline+xor-swizzled-ldmatrix-smem+l2-group-rasterization at 5.4208x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 172 | 1.0000x |
| 1 | round_01_mma-sync-tensor-core-tiles+cp-async-multi-stage-pipeline+ldmatrix-with-xor-swizzle+group-major-rasterization-for-l2-reuse | - | True | 36.32 | 4.5401x |
| 2 | round_02_128x256-tile-64x64-warp-tiles+fewer-ldmatrix-per-mma+3-stage-cp-async-dynamic-smem+l2-group-rasterization | - | True | 33.92 | 4.9156x |
| 3 | round_03_4-stage-cp-async-pipeline+128x256-tile-64x64-warp-tiles+xor-swizzled-ldmatrix-smem+l2-group-rasterization | - | True | 34.2 | 4.9566x |
| 4 | round_04_bk-64-to-halve-barriers+2-stage-cp-async-pipeline+128x256-tile-64x64-warp-tiles+xor-swizzled-ldmatrix-smem | - | True | 33.18 | 5.0875x |
| 5 | round_05_fragment-double-buffering-across-k-steps+bk-64-2-stage-cp-async-pipeline+128x256-tile-64x64-warp-tiles+xor-swizzled-ldmatrix-smem | - | True | 33.37 | 5.0912x |
| 6 | round_06_256x128-tile-64x64-warp-tiles+bk-64-2-stage-cp-async-pipeline+xor-swizzled-ldmatrix-smem+l2-group-rasterization | - | True | 31.13 | 5.4208x |
| 7 | round_07_group-rasterization-16-m-tiles+256x128-tile-64x64-warp-tiles+bk-64-2-stage-cp-async-pipeline+xor-swizzled-ldmatrix-smem | - | True | 32.55 | 5.2852x |
| 8 | round_08_group-rasterization-4-m-tiles+256x128-tile-64x64-warp-tiles+bk-64-2-stage-cp-async-pipeline+xor-swizzled-ldmatrix-smem | - | True | 33.76 | 5.1584x |
| 9 | round_09_fragment-double-buffering-across-k-steps+256x128-tile-64x64-warp-tiles+bk-64-2-stage-cp-async-pipeline+xor-swizzled-ldmatrix-smem | - | True | 32.07 | 5.3938x |
| 10 | round_10_4-stage-cp-async-pipeline-at-bk-32+256x128-tile-64x64-warp-tiles+xor-swizzled-ldmatrix-smem+l2-group-rasterization | - | True | 33.25 | 5.1819x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 14,
  "gpu_invocations": 322,
  "cost_usd": 0.1448393,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1007.9326166620012,
  "input_tokens": 1014723,
  "output_tokens": 86734,
  "reasoning_tokens": 37712,
  "reasoning_tokens_reported_responses": 14,
  "reasoning_tokens_missing_responses": 0
}
```
