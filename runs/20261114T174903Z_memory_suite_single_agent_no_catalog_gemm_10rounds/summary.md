# Optimization result

Benchmark: memory_gemm
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.2736

Best: round_10_interleaved-ldmatrix-and-mma-issue+bk-64-halves-barriers+xor-swizzled-a-tile+128x256-tile-minimizes-traffic at 5.2504x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 3.73 | 1.0000x |
| 1 | round_01_cp-async-multi-stage-pipeline+128x128x32-block-tile+padded-shared-strides+vectorized-float4-epilogue | - | True | 0.896 | 3.3359x |
| 2 | round_02_64x64-warp-tile+128x256x32-block-tile+cp-async-3-stage-pipeline+per-warp-fragment-epilogue | - | True | 0.7609 | 4.8174x |
| 3 | round_03_128x192-tile-for-wave-balance+4-stage-cp-async-pipeline+64x48-warp-tile+padded-shared-strides | - | True | 0.7726 | 4.0690x |
| 4 | round_04_two-ctas-per-sm+2-stage-cp-async-pipeline+64x32-warp-tile+barrier-and-mio-stall-hiding | - | True | 0.854 | 4.2902x |
| 5 | round_05_raw-mma-sync-ldmatrix+two-substep-operand-prefetch+race-fixed-barrier-ordering+128x256x32-with-3-cp-async-stages | - | True | 0.7495 | 4.8474x |
| 6 | round_06_16-warps-of-64x32+raw-mma-sync-ldmatrix+4-warps-per-sm-sub-partition+128x256x32-with-3-cp-async-stages | - | True | 0.769 | 4.7670x |
| 7 | round_07_bk-64-to-halve-barriers+rolling-two-buffer-fragment-prefetch+96x256x64-tile-with-2-cp-async-stages+raw-mma-sync-ldmatrix | - | True | 0.7578 | 4.8807x |
| 8 | round_08_bk-64-halves-barriers+128x192x64-tile-lowers-traffic+rolling-two-buffer-fragment-prefetch+raw-mma-sync-ldmatrix | - | True | 0.7383 | 4.9653x |
| 9 | round_09_bk-64-halves-barriers+xor-swizzled-a-tile-removes-padding+128x256-tile-minimizes-traffic+rolling-two-buffer-fragment-prefetch | - | True | 0.707 | 5.2329x |
| 10 | round_10_interleaved-ldmatrix-and-mma-issue+bk-64-halves-barriers+xor-swizzled-a-tile+128x256-tile-minimizes-traffic | - | True | 0.7045 | 5.2504x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 17,
  "gpu_invocations": 464,
  "cost_usd": 0.27361110000000005,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1644.203951609903,
  "input_tokens": 2142180,
  "output_tokens": 216590,
  "reasoning_tokens": 148180,
  "reasoning_tokens_reported_responses": 17,
  "reasoning_tokens_missing_responses": 0
}
```
