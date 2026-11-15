# Optimization result

Benchmark: gemm_square_16k
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.2413

Best: round_10_split-copy-issue-across-the-iteration+ldmatrix-results-fused-into-mma-order+bk-64-with-xor-swizzled-a-layout+grouped-rasterization-for-l2-reuse at 4.1831x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 394.9 | 1.0000x |
| 1 | round_01_mma-sync-tensor-cores-with-ldmatrix+4-stage-cp-async-pipeline+padded-shared-layout-no-bank-conflicts+grouped-block-rasterization-for-l2-reuse | - | True | 114.3 | 3.4630x |
| 2 | round_02_128x256-tile-with-512-threads-16-warps+mma-sync-tensor-cores-with-ldmatrix+3-stage-cp-async-pipeline+grouped-block-rasterization-for-l2-reuse | - | True | 105.9 | 3.7648x |
| 3 | round_03_64x64-warp-tiles-4-1-mma-per-ldmatrix+mma-sync-tensor-cores-with-ldmatrix+3-stage-cp-async-pipeline+grouped-block-rasterization-for-l2-reuse | - | True | 103.4 | 3.8615x |
| 4 | round_04_two-resident-blocks-per-sm+64x64-warp-tiles-4-1-mma-per-ldmatrix+2-stage-cp-async-pipeline+grouped-rasterization-for-l2-reuse | - | True | 115.5 | 3.4419x |
| 5 | round_05_interleaved-ldmatrix-mma-schedule+64x64-warp-tiles-4-1-mma-per-ldmatrix+3-stage-cp-async-pipeline+grouped-rasterization-for-l2-reuse | - | True | 103.7 | 3.8471x |
| 6 | round_06_placeholder | - | True | 99.64 | 3.9830x |
| 7 | round_07_bk-64-with-xor-swizzled-a-layout+64x64-warp-tiles-4-1-mma-per-ldmatrix+2-stage-cp-async-pipeline+grouped-rasterization-for-l2-reuse | - | True | 94.69 | 4.1590x |
| 8 | round_08_base-register-ldmatrix-addressing+bk-64-with-xor-swizzled-a-layout+64x64-warp-tiles-4-mma-per-ldmatrix+grouped-rasterization-for-l2-reuse | - | True | 95.67 | 4.1307x |
| 9 | round_09_ldmatrix-results-fused-into-mma-order+bk-64-with-xor-swizzled-a-layout+64x64-warp-tiles-4-mma-per-ldmatrix+grouped-rasterization-for-l2-reuse | - | True | 95.96 | 4.1739x |
| 10 | round_10_split-copy-issue-across-the-iteration+ldmatrix-results-fused-into-mma-order+bk-64-with-xor-swizzled-a-layout+grouped-rasterization-for-l2-reuse | - | True | 95.73 | 4.1831x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 16,
  "gpu_invocations": 322,
  "cost_usd": 0.24125296999999996,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 2570.0104361870326,
  "input_tokens": 1860640,
  "output_tokens": 200375,
  "reasoning_tokens": 153100,
  "reasoning_tokens_reported_responses": 16,
  "reasoning_tokens_missing_responses": 0
}
```
