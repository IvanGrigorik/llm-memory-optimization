```json
{
  "bottleneck": "DRAM bandwidth-bound: 94% of peak, 97% long-scoreboard stalls; only ~1 load in flight per warp (40 regs) limits memory-level parallelism.",
  "optimisation method": "Vectorize B reads to 128-bit (float4 = 8 FP16) per thread and unroll 4 k-steps so each warp keeps 4 independent wide loads in flight.",
  "modification plan": "Keep BN=64 and 448 blocks; 8 threads cover 64 cols (8 FP32 accumulators each), 64 k-groups x 128 steps; issue 4 independent float4 loads before the FMAs; reduce 64 smem partials at the end."
}
```
