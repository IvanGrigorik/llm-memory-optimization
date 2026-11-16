# Optimization result

Benchmark: gemm_mlp_prefill
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.2239

Best: round_09_split-a-b-fetches-over-16-mma-halves+group-m-16-l2-resident-working-set+evict-first-cs-stores-for-c+xor-swizzle-pipelined-fragments at 5.3508x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 170.7 | 1.0000x |
| 1 | round_01_cp-async-3-stage-pipeline+ldmatrix-mma-m16n8k16-tiles+padded-conflict-free-smem+grouped-rasterization-for-l2 | - | True | 39.21 | 4.1072x |
| 2 | round_02_128x256-tile-512-threads-16-warps+cp-async-3-stage-pipeline+ldmatrix-mma-m16n8k16+grouped-rasterization-for-l2 | - | True | 39.24 | 4.1364x |
| 3 | round_03_software-pipelined-ldmatrix-fragments+bk-64-with-3-stages+xor-swizzled-conflict-free-smem+grouped-rasterization-for-l2 | - | True | 33.62 | 4.8529x |
| 4 | round_04_128x256-tile-64x64-warp-tiles+2x-work-per-barrier+split-cp-async-over-mma-stream+pipelined-fragments-xor-swizzle | - | True | 32.16 | 5.0475x |
| 5 | round_05_front-loaded-cp-async-for-full-slack+128x256-tile-64x64-warp-tiles+pipelined-fragments-xor-swizzle+grouped-rasterization-for-l2 | - | True | 32.57 | 5.1023x |
| 6 | round_06_balanced-cp-async-placement+128x256-tile-64x64-warp-tiles+pipelined-fragments-xor-swizzle+grouped-rasterization-for-l2 | - | True | 32.59 | 5.0038x |
| 7 | round_07_split-a-b-fragment-fetches+interleave-fetch-with-16-mma-halves+128x256-tile-64x64-warp-tiles+xor-swizzle-grouped-rasterization | - | True | 33.24 | 4.9572x |
| 8 | round_08_group-m-16-for-l2-resident-working-set+evict-first-cs-stores-for-c+128x256-tile-xor-swizzle+pipelined-fragments-2-stage-cp-async | - | True | 31.44 | 5.3016x |
| 9 | round_09_split-a-b-fetches-over-16-mma-halves+group-m-16-l2-resident-working-set+evict-first-cs-stores-for-c+xor-swizzle-pipelined-fragments | - | True | 31.52 | 5.3508x |
| 10 | round_10_rebalanced-cp-async-piece-placement+split-a-b-fetches-over-16-mma-halves+group-m-16-evict-first-cs-stores+128x256-tile-xor-swizzle-bk-64 | - | True | 30.91 | 5.2031x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 15,
  "gpu_invocations": 342,
  "cost_usd": 0.22390608799999998,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 2030.7627095019998,
  "input_tokens": 1644970,
  "output_tokens": 213262,
  "reasoning_tokens": 159784,
  "reasoning_tokens_reported_responses": 15,
  "reasoning_tokens_missing_responses": 0
}
```
