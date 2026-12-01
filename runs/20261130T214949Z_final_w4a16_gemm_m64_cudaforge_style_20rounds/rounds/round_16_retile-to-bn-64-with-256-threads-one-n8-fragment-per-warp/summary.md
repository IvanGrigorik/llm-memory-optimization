{
  "bottleneck": "Occupancy only 39% (2.42 blocks/SM) due to 3-block register/shared-memory limit and 344-block grid; long-scoreboard and barrier stalls dominate.",
  "optimisation method": "Retile to BN=64 with 256 threads (one n8 fragment per warp) and __launch_bounds__(256,5), cutting CS to 16KB and registers to 51 to fit 5 blocks/SM.",
  "modification plan": "Change BN to 64; adjust repack mapping for 172 n-tiles and 8-column warps; set launch_bounds(256,5); keep SPLIT_K=4; reduction loops unchanged; grid becomes 688 blocks, all resident."
}
