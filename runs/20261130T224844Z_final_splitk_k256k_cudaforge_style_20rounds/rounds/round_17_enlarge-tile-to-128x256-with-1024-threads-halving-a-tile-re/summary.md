{
  "bottleneck": "L2 bandwidth saturation (93% throughput) from redundant A/B tile reloads; long-scoreboard stalls dominate.",
  "optimisation method": "Enlarge tile to 128x256 with 1024 threads, halving A-tile reloads and cutting L2 read traffic ~25%.",
  "modification plan": "Set BM=128, BN=256, THREADS=1024; warp_m=warp>>3, warp_n=warp&7; A chunks 512 (tid<512), B chunks 1024 (tid&31), swizzle row&31; shared 48KB; launch_bounds(1024,1); grid x=N/256."
}
