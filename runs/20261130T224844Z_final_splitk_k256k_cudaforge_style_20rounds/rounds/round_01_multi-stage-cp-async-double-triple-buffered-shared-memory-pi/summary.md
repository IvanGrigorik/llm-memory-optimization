{
  "bottleneck": "70.6% long-scoreboard stalls from synchronous un-pipelined global loads; only 15% occupancy and 0.9% tensor-pipe utilisation.",
  "optimisation method": "Multi-stage cp.async double/triple-buffered shared-memory pipeline with larger 128x128x32 tiles and 8 warps to overlap global loads with WMMA.",
  "modification plan": "Switch to BM=BN=128, BK=32, 8 warps; replace the load/sync loop with 3-stage cp.async commit/wait groups so MMA overlaps the next K-tile's loads; keep registers <=80 for higher occupancy."
}
