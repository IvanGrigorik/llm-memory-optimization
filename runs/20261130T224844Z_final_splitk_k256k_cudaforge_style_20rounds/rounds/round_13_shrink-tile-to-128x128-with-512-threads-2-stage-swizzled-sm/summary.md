{
  "bottleneck": "Only 1 block/SM (96 KB smem, 62 regs) limits occupancy to 66%, causing 28% barrier stalls waiting on cp.async.",
  "optimisation method": "Shrink tile to 128x128 with 512 threads, 2-stage swizzled smem, and cap registers to 42 to run 3 blocks/SM (100% occupancy).",
  "modification plan": "Set BM=BN=128, THREADS=512, STAGES=2, SPLIT_K=16; replace padded smem with XOR swizzle; use __launch_bounds__(512,3)."
}
