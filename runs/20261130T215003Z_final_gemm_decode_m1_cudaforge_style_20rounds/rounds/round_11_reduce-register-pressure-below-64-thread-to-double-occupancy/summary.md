{
  "bottleneck": "Register-limited occupancy (2 blocks/SM, 33% warps) causes 88.5% long-scoreboard stalls; DRAM already 96.7%.",
  "optimisation method": "Reduce register pressure below 64/thread to double occupancy by replacing the 16-live-uint4 register double-buffer with a 2-stage cp.async shared-memory pipeline.",
  "modification plan": "Keep 8 FP32 accumulators; stage B tiles (8x256 halfs) in shared memory via cp.async with two buffers; sync and consume; target 4 blocks/SM."
}
