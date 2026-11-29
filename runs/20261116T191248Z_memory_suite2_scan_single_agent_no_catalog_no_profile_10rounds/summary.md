# Optimization result

Benchmark: memory_scan
Status: complete
Reason: Completed all 10 optimization rounds
Mode: source_only
Estimated model cost: $0.1632

Best: round_07_write-through-stwt-stores+16384-element-tiles+static-status-buffer-no-per-call-alloc+single-pass-decoupled-look-back at 2.1642x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 5.876 | 1.0000x |
| 1 | round_01_single-pass-decoupled-look-back+uint4-vectorized-load-store+warp-shuffle-block-scan+inclusive-prefix-status-word | - | True | 3.257 | 1.8026x |
| 2 | round_02_non-temporal-ldcs-stcs-streaming+single-warp-flat-warp-total-scan+single-pass-decoupled-look-back+uint4-vectorized-load-store | - | True | 3.253 | 1.8027x |
| 3 | round_03_512-threads-4-uint4-per-thread+higher-occupancy-hides-look-back-bubble+single-pass-decoupled-look-back+non-temporal-streaming-loads-stores | - | True | 3.253 | 1.8022x |
| 4 | round_04_static-status-buffer-no-per-call-alloc+epoch-tagged-status-words+pure-spin-look-back+single-pass-decoupled-look-back | - | True | 2.72 | 2.1559x |
| 5 | round_05_16384-element-tiles-fewer-look-backs+static-status-buffer-no-per-call-alloc+epoch-tagged-status-words+single-pass-decoupled-look-back | - | True | 2.716 | 2.1590x |
| 6 | round_06_early-aggregate-publish-inside-warp-0+one-fewer-syncthreads+nanosleep-backoff-on-look-back-spin+single-pass-decoupled-look-back | - | True | 2.762 | 2.1218x |
| 7 | round_07_write-through-stwt-stores+16384-element-tiles+static-status-buffer-no-per-call-alloc+single-pass-decoupled-look-back | - | True | 2.709 | 2.1642x |
| 8 | round_08_ldg-read-only-loads+write-through-stwt-stores+16384-element-tiles+single-pass-decoupled-look-back | - | True | 2.732 | 2.1471x |
| 9 | round_09_early-aggregate-publish-fewer-barriers+no-spin-backoff+write-through-stwt-stores+single-pass-decoupled-look-back | - | True | 2.736 | 2.1439x |
| 10 | round_10_earliest-aggregate-publish+single-fused-offset-add-pass+write-through-stwt-stores+single-pass-decoupled-look-back | - | True | 2.744 | 2.1380x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 14,
  "gpu_invocations": 453,
  "cost_usd": 0.16324869400000003,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1400.545429706006,
  "input_tokens": 1217480,
  "output_tokens": 149441,
  "reasoning_tokens": 113428,
  "reasoning_tokens_reported_responses": 14,
  "reasoning_tokens_missing_responses": 0
}
```
