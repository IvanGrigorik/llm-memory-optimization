# Optimization result

Benchmark: memory_transpose
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.1539

Best: round_09_transposed-grid-mapping+4x4-register-blocked-transpose+swizzled-conflict-free-shared-layout+vectorized-128-bit-global-accesses at 2.2442x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 1.47 | 1.0000x |
| 1 | round_01_shared-memory-tiling+vectorized-128-bit-loads-and-stores+padded-shared-layout+scalar-edge-fallback | - | True | 0.6758 | 2.1758x |
| 2 | round_02_shared-memory-tiling+vectorized-128-bit-loads-and-stores+streaming-cache-hints-ldcs-stcs+padded-shared-layout | - | True | 0.6748 | 2.1792x |
| 3 | round_03_4x4-register-blocked-transpose+vectorized-shared-memory-accesses+swizzled-conflict-free-shared-layout+vectorized-128-bit-global-accesses | - | True | 0.6737 | 2.1825x |
| 4 | round_04_non-square-128x64-tile+512b-contiguous-warp-stores+4x4-register-blocked-transpose+swizzled-conflict-free-shared-layout | - | True | 0.6779 | 2.1692x |
| 5 | round_05_grouped-block-ordering-for-dram-locality+4x4-register-blocked-transpose+swizzled-conflict-free-shared-layout+vectorized-128-bit-global-accesses | - | True | 0.6756 | 2.1766x |
| 6 | round_06_write-through-streaming-stores+4x4-register-blocked-transpose+swizzled-conflict-free-shared-layout+vectorized-128-bit-global-accesses | - | True | 0.6738 | 2.1824x |
| 7 | round_07_l1-bypassing-vector-loads-ldcg+unchecked-interior-fast-path+write-through-streaming-stores+4x4-register-blocked-transpose | - | True | 0.687 | 2.1405x |
| 8 | round_08_unchecked-interior-fast-path+write-through-streaming-stores+4x4-register-blocked-transpose+swizzled-conflict-free-shared-layout | - | True | 0.6849 | 2.1469x |
| 9 | round_09_transposed-grid-mapping+4x4-register-blocked-transpose+swizzled-conflict-free-shared-layout+vectorized-128-bit-global-accesses | - | True | 0.6552 | 2.2442x |
| 10 | round_10_transposed-grid-mapping+evict-first-streaming-reads-ldcs+4x4-register-blocked-transpose+swizzled-conflict-free-shared-layout | - | True | 0.674 | 2.1817x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 14,
  "gpu_invocations": 452,
  "cost_usd": 0.15393085399999998,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1791.913419606979,
  "input_tokens": 1180120,
  "output_tokens": 130201,
  "reasoning_tokens": 107839,
  "reasoning_tokens_reported_responses": 14,
  "reasoning_tokens_missing_responses": 0
}
```
