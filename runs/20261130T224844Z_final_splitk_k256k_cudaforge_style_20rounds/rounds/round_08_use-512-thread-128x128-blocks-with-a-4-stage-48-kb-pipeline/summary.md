{
  "bottleneck": "Only one 1024-thread block fits per SM (register/shared-memory limited), causing 30% barrier stalls and 8.7% tensor-pipe utilization.",
  "optimisation method": "Use 512-thread 128x128 blocks with a 4-stage 48 KB pipeline, enabling two resident blocks per SM to overlap __syncthreads barriers.",
  "modification plan": "Set BM=BN=128, THREADS=512, STAGES=4; map 16 warps as 4x4 32x32 tiles; keep four WMMA accumulators and 64 regs; launch grid (8,8,8)."
}
