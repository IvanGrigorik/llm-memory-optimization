# Optimization result

Benchmark: gemm_wide_k256
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1454

Best: round_07_64x64-warp-tile+4-stage-cp-async-pipeline+smem-staged-streaming-stores at 2.4572x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 19.91 | 1.0000x |
| 1 | round_01_mma-sync-tensor-cores+cp-async-double-buffering+ldmatrix-padded-smem | - | True | 9.056 | 2.1124x |
| 2 | round_02_smem-staged-16-byte-coalesced-stores+mma-sync-tensor-cores+cp-async-double-buffering | - | True | 9.06 | 2.1383x |
| 3 | round_03_4-stage-cp-async-pipeline+smem-staged-16-byte-streaming-stores+mma-sync-tensor-cores | - | True | 9.05 | 2.1426x |
| 4 | round_04_wider-128x256-block-tile+3-stage-cp-async-pipeline+smem-staged-16-byte-streaming-stores+mma-sync-tensor-cores | - | True | 8.53 | 2.2431x |
| 5 | round_05_4-stage-dynamic-smem-pipeline+wider-128x256-block-tile+smem-staged-streaming-stores | - | True | 8.548 | 2.2684x |
| 6 | round_06_transposed-256x128-block-tile+3-stage-cp-async-pipeline+smem-staged-streaming-stores | - | True | 9.119 | 2.1264x |
| 7 | round_07_64x64-warp-tile+4-stage-cp-async-pipeline+smem-staged-streaming-stores | - | True | 7.893 | 2.4572x |
| 8 | round_08_two-128x128-blocks-per-sm+64x64-warp-tile+4-stage-cp-async-pipeline+smem-staged-streaming-stores | - | True | 9.138 | 2.1483x |
| 9 | round_09_bk-32-with-fewer-barriers+64x64-warp-tile+3-stage-cp-async-pipeline+smem-staged-streaming-stores | - | True | 8.496 | 2.3138x |
| 10 | round_10_5-stage-cp-async-pipeline+64x64-warp-tile+128x256-block-tile+smem-staged-streaming-stores | - | True | 8.073 | 2.4238x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 15,
  "gpu_invocations": 322,
  "cost_usd": 0.1454017,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 709.5841788539983,
  "input_tokens": 1026127,
  "output_tokens": 85578,
  "reasoning_tokens": 34515,
  "reasoning_tokens_reported_responses": 15,
  "reasoning_tokens_missing_responses": 0
}
```
