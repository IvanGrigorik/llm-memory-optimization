```json
{
  "bottleneck": "DRAM bandwidth saturated at 96.6% of peak; 67.9% long-scoreboard stalls from narrow 8-byte loads limit memory-level parallelism and per-warp bytes in flight.",
  "optimisation method": "Widen B loads from 64-bit uint2 to 128-bit uint4 (8 halfs), doubling bytes in flight per warp and halving load instructions to close the gap to peak DRAM.",
  "modification plan": "Set COLS_PER_THREAD=8 and KG=8 warps each covering the full 256 columns with K_PER_KG=128; load uint4 per row into 8 FP32 accumulators; reduce 8 warps' partials and atomicAdd to C."
}
```
