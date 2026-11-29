# Optimization result

Benchmark: memory_scan
Status: complete
Reason: Completed all 10 optimization rounds
Mode: source_only
Estimated model cost: $0.1914

Best: round_06_occupancy-diagnostic-probe+decoupled-look-back-single-pass+streaming-loads-and-stores at 1.8865x vs baseline

[Best source](best/source/) · [Rounds](rounds/)

| Round | Name | Built on | Correct | Time (ms) | Speedup vs baseline |
|---|---|---|---|---|---|
| 0 | round_00_baseline | - | True | 5.87 | 1.0000x |
| 1 | round_01_single-pass-decoupled-look-back+uint4-coalesced-loads-and-stores+shared-memory-staging-for-layout+warp-shuffle-block-scan | - | True | 3.167 | 1.8494x |
| 2 | round_02_higher-occupancy-via-smaller-blocks+decoupled-look-back-single-pass+uint4-coalesced-loads-and-stores+warp-shuffle-block-scan | - | True | 3.163 | 1.8548x |
| 3 | round_03_wide-parallel-look-back-loads+decoupled-look-back-single-pass+uint4-coalesced-loads-and-stores+warp-shuffle-block-scan | - | True | 3.155 | 1.8599x |
| 4 | round_04_persistent-blocks-with-ticketed-tiles+prefetch-next-tile-into-registers+decoupled-look-back-single-pass+wide-parallel-look-back-loads | - | True | 6.324 | 0.9273x |
| 5 | round_05_streaming-loads-and-stores+decoupled-look-back-single-pass+wide-parallel-look-back-loads+uint4-coalesced-loads-and-stores | - | True | 3.129 | 1.8737x |
| 6 | round_06_occupancy-diagnostic-probe+decoupled-look-back-single-pass+streaming-loads-and-stores | - | True | 3.109 | 1.8865x |
| 7 | round_07_larger-tiles-per-block+decoupled-look-back-single-pass+streaming-loads-and-stores+wide-parallel-look-back-loads | - | True | 3.165 | 1.8519x |
| 8 | round_08_decoupled-look-back-single-pass+streaming-loads-and-stores+uint4-coalesced-loads-and-stores+warp-shuffle-block-scan | - | True | 3.15 | 1.8627x |
| 9 | round_09_decoupled-look-back-single-pass+streaming-loads-and-stores+wide-parallel-look-back-loads+warp-shuffle-block-scan | - | True | 3.135 | 1.8710x |
| 10 | round_10_decoupled-look-back-single-pass+streaming-loads-and-stores+wide-parallel-look-back-loads+warp-shuffle-block-scan | - | True | 3.115 | 1.8834x |

Every correct round is timed in alternating batches against the baseline (round 0).
Profiler timing is never used for speedups.

Usage:
```json
{
  "llm_calls": 16,
  "gpu_invocations": 453,
  "cost_usd": 0.19142810000000002,
  "llm_retries": 0,
  "llm_failed_attempts": 0,
  "elapsed_seconds": 755.8846088589926,
  "input_tokens": 1302166,
  "output_tokens": 122423,
  "reasoning_tokens": 71169,
  "reasoning_tokens_reported_responses": 16,
  "reasoning_tokens_missing_responses": 0
}
```
