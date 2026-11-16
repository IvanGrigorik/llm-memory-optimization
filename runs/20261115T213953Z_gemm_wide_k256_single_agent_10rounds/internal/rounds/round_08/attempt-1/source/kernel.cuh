// FP16xFP16->FP32 GEMM, fixed 32768x32768x256.
// v8: combines the two independent wins: 128x256 output tile (read traffic per output byte 1.5x
// instead of 2.0x, 1 KB contiguous write runs) with the round-7 epilogue (per-warp 16x32 staging
// tile -> one full 128 B C line per 512 B st.global.wt.v4 request). 512 threads, 16 warps (2x8),
// warp tile 64x32, 3-stage cp.async pipeline with one __syncthreads per k-iteration.
#pragma once_placeholder
