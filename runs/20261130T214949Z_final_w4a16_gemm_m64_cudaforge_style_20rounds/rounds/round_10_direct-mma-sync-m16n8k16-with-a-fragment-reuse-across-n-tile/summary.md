{
  "bottleneck": "Register pressure (104 regs/thread) limits occupancy to 2 blocks/SM; WMMA reloads each A fragment per n-tile, driving 16.4% short-scoreboard stalls and 8.3% tensor utilization.",
  "optimisation method": "Direct mma.sync m16n8k16 with A-fragment reuse across n-tiles and launch_bounds(256,3) to cut registers below 85 and enable 3 blocks/SM.",
  "modification plan": "Load one A fragment per k-step, issue paired n8 MMAs for all its n-tiles, replace wmma fragments with explicit mma.sync accumulators, set launch_bounds(256,3); verify no spills."
}
