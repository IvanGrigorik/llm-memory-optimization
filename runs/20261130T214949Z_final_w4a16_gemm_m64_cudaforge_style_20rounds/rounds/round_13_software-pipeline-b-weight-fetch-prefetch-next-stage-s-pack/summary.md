{
  "bottleneck": "Long-scoreboard stalls (24%) from synchronous int4 B-weight global loads that are dequantized immediately, preventing overlap with MMA compute.",
  "optimisation method": "Software-pipeline B-weight fetch: prefetch next stage's packed uint2 and scale into registers, compute current stage, then dequantize prefetched values to shared memory.",
  "modification plan": "Split load_w4a16_stage into prefetch and dequantize phases; issue prefetch for it+1 before MMA loop, dequantize after; preserve prologue, epilogue, and 3-CTA occupancy."
}
