# Optimization result

Benchmark: kernelbench_l1_40_layernorm
Status: complete
Reason: Completed all 10 optimization rounds
Mode: profiler_guided
Estimated model cost: $0.2116

Best: round_06_per-row-l2-blocking+float2-interleaved-partials+l1-bypassing-streaming-loads+streaming-stores-to-preserve-l2 at 10.2700x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 6.989 | 1.0000x |
| 1 | round_01_multi-block-per-row-decomposition+float4-vectorized-access+row-offset-centered-statistics+2d-grid-row-fastest-ordering | - | True | 1.011 | 6.9218x |
| 2 | round_02_l2-row-group-blocking+streaming-stores-to-preserve-l2+multi-block-per-row-decomposition+float4-vectorized-access | - | True | 1.018 | 6.8762x |
| 3 | round_03_per-row-l2-blocking+reverse-order-pass-2-traversal+streaming-stores-to-preserve-l2+float4-vectorized-access | - | True | 0.6875 | 10.1690x |
| 4 | round_04_2-way-unrolled-loads+per-row-l2-blocking+streaming-stores-to-preserve-l2+float4-vectorized-access | - | True | 0.7163 | 10.0103x |
| 5 | round_05_fused-pipelined-pass-1-and-pass-2+per-row-l2-blocking+streaming-stores-to-preserve-l2+float2-interleaved-partials | - | True | 0.9006 | 7.7683x |
| 6 | round_06_per-row-l2-blocking+float2-interleaved-partials+l1-bypassing-streaming-loads+streaming-stores-to-preserve-l2 | - | True | 0.682 | 10.2700x |
| 7 | round_07_2-way-unrolled-statistics-pass+per-row-l2-blocking+float2-interleaved-partials+streaming-stores-to-preserve-l2 | - | True | 0.6821 | 10.2604x |
| 8 | round_08_2-row-l2-group-to-halve-launches+write-through-stores+reverse-order-pass-2-traversal+float2-interleaved-partials | - | True | 1.007 | 7.1356x |
| 9 | round_09_per-row-l2-blocking+l1-bypassing-loads-for-all-streams+float2-interleaved-partials+streaming-stores-to-preserve-l2 | - | True | 0.7506 | 9.6055x |
| 10 | round_10_fused-pipelined-passes+same-direction-chunk-traversal+per-row-l2-blocking+streaming-stores-to-preserve-l2 | - | True | 0.9082 | 7.7211x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 15,
  "gpu_invocations": 464,
  "cost_usd": 0.211581902,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1676.8903265299741,
  "input_tokens": 1615621,
  "output_tokens": 181126,
  "reasoning_tokens": 140659,
  "reasoning_tokens_reported_responses": 15,
  "reasoning_tokens_missing_responses": 0
}
```
