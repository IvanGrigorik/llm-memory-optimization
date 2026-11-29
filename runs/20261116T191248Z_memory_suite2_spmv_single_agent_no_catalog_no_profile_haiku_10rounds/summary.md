# Optimization result

Benchmark: memory_spmv
Status: complete
Reason: Completed all 10 optimization rounds
Mode: source_only
Estimated model cost: $0.1191

Best: round_10_larger-chunk-per-block+dynamic-shared-memory-for-big-tiles+eliminate-memset-and-most-atomics+precomputed-chunk-row-boundaries at 2.4570x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 6.108 | 1.0000x |
| 1 | round_01_nnz-balanced-chunk-decomposition+smem-product-staging+evict-first-streaming-loads | - | True | 2.849 | 2.1434x |
| 2 | round_02_evict-last-l2-policy-for-x-gathers+evict-first-streaming-for-matrix-data+nnz-balanced-chunk-decomposition+smem-product-staging | - | True | 2.858 | 2.1418x |
| 3 | round_03_higher-occupancy-via-smaller-smem+nnz-balanced-chunk-decomposition+smem-product-staging | - | True | 2.905 | 2.1062x |
| 4 | round_04_precomputed-chunk-row-boundaries+nnz-balanced-chunk-decomposition+smem-product-staging+atomic-row-accumulation | - | True | 2.873 | 2.1312x |
| 5 | round_05_warp-cooperative-long-row-reduction+precomputed-chunk-row-boundaries+smem-product-staging+nnz-balanced-chunk-decomposition | - | True | 2.852 | 2.1466x |
| 6 | round_06_eliminate-memset-and-most-atomics+precomputed-chunk-row-boundaries+warp-cooperative-long-row-reduction+bypass-l1-for-x-gathers | - | True | 2.704 | 2.2639x |
| 7 | round_07_prefetch-row-ptr-pairs-early+eliminate-memset-and-most-atomics+precomputed-chunk-row-boundaries+warp-cooperative-long-row-reduction | - | True | 2.764 | 2.2203x |
| 8 | round_08_smaller-chunk-for-higher-occupancy+eliminate-memset-and-most-atomics+precomputed-chunk-row-boundaries+warp-cooperative-long-row-reduction | - | True | 2.8 | 2.1924x |
| 9 | round_09_larger-chunk-per-block+eliminate-memset-and-most-atomics+precomputed-chunk-row-boundaries+warp-cooperative-long-row-reduction | - | True | 2.551 | 2.4041x |
| 10 | round_10_larger-chunk-per-block+dynamic-shared-memory-for-big-tiles+eliminate-memset-and-most-atomics+precomputed-chunk-row-boundaries | - | True | 2.491 | 2.4570x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 13,
  "gpu_invocations": 441,
  "cost_usd": 0.11906660000000001,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 646.5630709909892,
  "input_tokens": 721441,
  "output_tokens": 93845,
  "reasoning_tokens": 61888,
  "reasoning_tokens_reported_responses": 13,
  "reasoning_tokens_missing_responses": 0
}
```
