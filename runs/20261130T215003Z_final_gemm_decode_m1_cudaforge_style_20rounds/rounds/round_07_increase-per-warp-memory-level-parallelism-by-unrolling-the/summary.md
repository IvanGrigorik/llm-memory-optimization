{
  "bottleneck": "DRAM bandwidth saturation (94.4% peak) with 96.6% long-scoreboard stalls; remaining headroom is memory-level parallelism.",
  "optimisation method": "Increase per-warp memory-level parallelism by unrolling the K loop 8–16x and issuing all B uint4 loads before accumulation.",
  "modification plan": "Replace the 4-row step with an 8/16-row unrolled step that loads all B uint4 and A half2 values first, then accumulates; keep launch bounds and split-K atomics."
}
