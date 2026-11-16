# Optimization result

Benchmark: memory_paged_attention
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1643

Best: round_06_software-pipelined-k-v-prefetch+shared-memory-page-table-staging+split-kv-chunking+gqa-kv-sharing-across-query-heads at 4.3525x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 11.44 | 1.0000x |
| 1 | round_01_split-kv-chunking+gqa-kv-sharing-across-query-heads+16-byte-vector-kv-loads+multi-token-unroll-for-mlp | - | True | 2.619 | 4.0706x |
| 2 | round_02_finer-split-kv-chunks-for-tail-balance+gqa-kv-sharing-across-query-heads+16-byte-vector-kv-loads+multi-token-unroll-for-mlp | - | True | 2.655 | 4.1640x |
| 3 | round_03_more-loads-in-flight-per-thread+split-kv-chunking+gqa-kv-sharing-across-query-heads+16-byte-vector-kv-loads | - | True | 2.613 | 4.1496x |
| 4 | round_04_shared-memory-page-table-staging+split-kv-chunking+gqa-kv-sharing-across-query-heads+16-byte-vector-kv-loads | - | True | 2.617 | 4.3488x |
| 5 | round_05_software-pipelined-k-v-prefetch+shared-memory-page-table-staging+split-kv-chunking+gqa-kv-sharing-across-query-heads | - | True | 2.64 | 4.2587x |
| 6 | round_06_software-pipelined-k-v-prefetch+shared-memory-page-table-staging+split-kv-chunking+gqa-kv-sharing-across-query-heads | - | True | 2.644 | 4.3525x |
| 7 | round_07_fused-split-kv-merge-via-last-block+shared-memory-page-table-staging+gqa-kv-sharing-across-query-heads+16-byte-vector-kv-loads | - | True | 2.619 | 4.3431x |
| 8 | round_08_larger-split-kv-chunks+fused-split-kv-merge-via-last-block+gqa-kv-sharing-across-query-heads+16-byte-vector-kv-loads | - | True | 2.591 | 4.3350x |
| 9 | round_09_larger-split-kv-chunks+fused-split-kv-merge-via-last-block+gqa-kv-sharing-across-query-heads+16-byte-vector-kv-loads | - | True | 2.596 | 4.3252x |
| 10 | round_10_more-loads-in-flight-per-thread+larger-split-kv-chunks+fused-split-kv-merge-via-last-block+gqa-kv-sharing-across-query-heads | - | True | 2.589 | 4.2603x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 16,
  "gpu_invocations": 452,
  "cost_usd": 0.1642612,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 887.7587325009954,
  "input_tokens": 1195752,
  "output_tokens": 89372,
  "reasoning_tokens": 29820,
  "reasoning_tokens_reported_responses": 16,
  "reasoning_tokens_missing_responses": 0
}
```
