{
  "bottleneck": "Low occupancy: 126 registers and 49.9 KB shared limit to two 256-thread blocks (16 warps/SM, 29% active), causing short-scoreboard/barrier stalls.",
  "optimisation method": "Restructure to 512-thread blocks with 16 warps and 32x32 warp tiles, cap registers at 64 via launch_bounds(512,2) to fit two blocks and 32 warps/SM.",
  "modification plan": "Change THREADS to 512, remap warp_m=warp/4, warp_n=warp%4, use 2x2 accumulator fragments; keep 3-stage smem; simplify address math to meet 64-register limit; verify 2 blocks/SM."
}
