```json
{
  "bottleneck": "DRAM-bandwidth bound: 94.6% DRAM throughput with 98.6% long-scoreboard stalls from 64-bit B loads; no data reuse.",
  "optimisation method": "Use 128-bit B loads with eight FP32 accumulators per thread, doubling tile width and split-K to keep 448 blocks and 48 warps/SM.",
  "modification plan": "Set BN=4096, K_SPLITS=64, COLS_PER_THREAD=8; load uint4, keep THREADS=512 and launch_bounds(512,3); use 8 accumulators and atomicAdd."
}
```
