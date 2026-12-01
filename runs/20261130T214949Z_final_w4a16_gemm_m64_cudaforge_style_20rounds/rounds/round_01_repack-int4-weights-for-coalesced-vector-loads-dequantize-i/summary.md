{
  "bottleneck": "Scalar FP32 loop with one thread per output: 880M instructions, 29% long-scoreboard stalls, tensor pipe 0%—compute/issue bound, not DRAM.",
  "optimisation method": "Repack int4 weights for coalesced vector loads; dequantize into shared-memory FP16 tiles and use tensor-core mma.sync FP16 GEMM.",
  "modification plan": "Repack weights in prepare; main kernel tiles 64x128 outputs per block, stages x and dequantized int4 weights in shared memory, uses ldmatrix plus mma.sync m16n8k16, writes FP16 accumulators."
}
