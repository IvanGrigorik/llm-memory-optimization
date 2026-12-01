{
  "bottleneck": "Long-scoreboard and barrier stalls (35.7%/24.6%) from shallow 3-stage cp.async pipeline; A loads use padded layout preventing more stages without losing occupancy.",
  "optimisation method": "Replace padded A with XOR-swizzled layout, enabling a 4-stage cp.async pipeline within 17.4KB shared memory and preserving 5 blocks/SM.",
  "modification plan": "Set STAGES=4, remove +8 padding, swizzle chunk = chunk ^ ((row>>1)&3) in load_A_stage and ldmatrix; preload 3 stages, use cp_async_wait_group_2."
}
