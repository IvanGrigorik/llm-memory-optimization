```json
{
  "bottleneck": "High long-scoreboard stalls (95.5%) from streaming B loads; memory-level parallelism per warp is insufficient to fully saturate DRAM despite 97% occupancy.",
  "optimisation method": "Double per-thread ILP: each thread computes 16 columns, issuing two independent 16-byte B loads per K iteration to increase outstanding memory requests.",
  "modification plan": "Set THREADS=256, COLS_PER_THREAD=16, keep BN=4096 and K_SPLITS=64; load two uint4s per iteration, accumulate 16 FP32 values, and retain the same grid and atomics."
}
```
