{
  "bottleneck": "Shared-memory limit caps occupancy at 2 blocks/SM (32 warps), causing 45% long-scoreboard stalls and preventing full DRAM saturation.",
  "optimisation method": "Replace the 64x65 float partial shared buffer with warp-shuffle intra-warp reduction plus a 16x64 float cross-warp buffer, cutting shared memory enough for 3 blocks/SM.",
  "modification plan": "Use __shfl_down_sync to reduce each thread's 8 accumulators across the 4 same-col_group lanes per warp, store one 64-float partial per warp in 16x64 shared, then reduce 16 warps per column and write C."
}
