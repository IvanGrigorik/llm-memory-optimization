```json
{
  "bottleneck": "DRAM bandwidth saturated (97%) with 89% long-scoreboard stalls; scattered 512B warp loads across K rows reduce memory efficiency.",
  "optimisation method": "Retile to 2048-column blocks where all warps load adjacent columns of the same K row, using direct vectorized global loads and per-thread accumulators to eliminate shared-memory staging and cross-warp reduction.",
  "modification plan": "Set BN=2048, THREADS=512 (16 warps), K_SPLITS=32; each warp owns 128 columns (4 per lane). Loop K with unrolled uint2 loads, accumulate 4 FP32, then atomicAdd to C."
}
```
