{
  "bottleneck": "Shared-memory-limited occupancy: 50.7 KB/block permits only 1 block/SM (16.7% warps), causing short-scoreboard/barrier stalls and low tensor/DRAM utilization.",
  "optimisation method": "Shrink shared-memory footprint so two 256-thread blocks fit per SM, doubling active warps to 16 without changing tile shape or pipeline depth.",
  "modification plan": "Set BN_PAD=132, reducing SHARED_BYTES to 49,920 B; keep STAGES=3 and __launch_bounds__(256,2), and update the dynamic-smem attribute."
}
