```json
{
  "bottleneck": "DRAM read bandwidth saturated at 95.8% of peak with 96.7% long-scoreboard stalls; ~4% lost to a 44-CTA partial second wave (896 blocks vs 852 resident slots).",
  "optimisation method": "Raise K_SPLITS from 8 to 32 so the trailing partial wave holds 176 CTAs instead of 44, keeping enough memory-level parallelism to sustain full DRAM bandwidth.",
  "modification plan": "Set K_SPLITS=32 in gemm_opt (K_PER_SPLIT=256, ITERATIONS=32, grid=(112,32)=3584 CTAs). All other code, including the atomicAdd epilogue, is unchanged."
}
```
