# Optimization result

Benchmark: memory_w4a16_gemv
Status: complete
Reason: Completed all 10 optimization rounds
Mode: source_only
Estimated model cost: $0.2056

Best: round_07_block-k-split-4kb-contiguous-reads+one-barrier-per-column-group+streaming-ldcs-weight-loads+bit-trick-nibble-dequant at 19.3510x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 10.45 | 1.0000x |
| 1 | round_01_coalesced-weight-loads-via-warp-k-split+single-weight-pass-for-all-m-rows+x-vector-reused-across-8-columns+bit-trick-nibble-dequant-no-i2f | - | True | 0.6482 | 16.0039x |
| 2 | round_02_16b-per-lane-weight-loads+clamped-tail-masking+single-weight-pass-for-all-m-rows+bit-trick-nibble-dequant | - | True | 0.563 | 18.4255x |
| 3 | round_03_streaming-ldcs-weight-loads+16b-per-lane-weight-loads+clamped-tail-masking+bit-trick-nibble-dequant | - | True | 0.5437 | 19.0572x |
| 4 | round_04_block-k-split-4kb-contiguous-reads+streaming-ldcs-weight-loads+smem-cross-warp-reduction+bit-trick-nibble-dequant | - | True | 0.5366 | 19.3261x |
| 5 | round_05_finer-block-grid-less-tail-quantization+one-barrier-per-column-group+block-k-split-4kb-contiguous-reads+streaming-ldcs-weight-loads | - | True | 0.5386 | 19.2194x |
| 6 | round_06_8kb-contiguous-weight-reads-per-row+16-warps-per-block-splitting-k+streaming-ldcs-weight-loads+smem-cross-warp-reduction | - | True | 0.6114 | 16.9479x |
| 7 | round_07_block-k-split-4kb-contiguous-reads+one-barrier-per-column-group+streaming-ldcs-weight-loads+bit-trick-nibble-dequant | - | True | 0.5366 | 19.3510x |
| 8 | round_08_8kb-contiguous-weight-reads-per-row+two-adjacent-512b-loads-per-lane+streaming-ldcs-weight-loads+smem-cross-warp-reduction | - | True | 0.593 | 17.5023x |
| 9 | round_09_64-columns-per-block-fewer-blocks+block-k-split-4kb-contiguous-reads+streaming-ldcs-weight-loads+bit-trick-nibble-dequant | - | True | 0.5572 | 18.6086x |
| 10 | round_10_streaming-hints-on-scales-and-y+block-k-split-4kb-contiguous-reads+streaming-ldcs-weight-loads+bit-trick-nibble-dequant | - | True | 0.555 | 18.6974x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 15,
  "gpu_invocations": 441,
  "cost_usd": 0.20557577600000004,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 1669.8218152300105,
  "input_tokens": 1580287,
  "output_tokens": 172475,
  "reasoning_tokens": 137712,
  "reasoning_tokens_reported_responses": 15,
  "reasoning_tokens_missing_responses": 0
}
```
