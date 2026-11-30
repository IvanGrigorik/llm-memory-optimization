
Round 9 (0.0829 ms, 66.4 us) is now the best kernel and it is at the end of its road: issued instructions fell to 9.36M, shared wavefronts to 8.21M, shared-store bank conflicts to 73k, yet time did not improve over round 4. The wall is a hard arithmetic fact: with 8 warps per block, 2 n-tiles per warp and a 16-row x 16-column warp tile, the total number of warps is (m/16) x (n/8) / 2 = 4 x 1376 / 2 = 2752, i.e. 19.4 warps per SM, no matter how the columns are tiled. The grid (344 blocks = 2.42 blocks/SM) is the binding constraint: only ~18 warps/SM can be resident, 84.7% of scheduler cycles have no eligible warp, and the stalls are mio_throttle 34.6% + barrier 21.4% + short_scoreboard 12.7% - all latency-hiding failures. Meanwhile the hardware floors are DRAM 23.8 MB = 24.8 us and shared wavefronts 8.21M = 27.9 us, so a well-overlapped version of this exact algorithm is ~35 us, not 66.

THE CHANGE: split k in half across blocks, doubling the warp count to 5504 (38.8/SM) with the SAME shared traffic per mma and the SAME DRAM traffic for the weights (each k-half of each column is read by exactly one block). Combine the two k-halves with a tiny second kernel.

Concretely, on top of round 9 (keep its inner loop byte for byte):

1) GRID AND BLOCK MAPPING. Launch `w4a16_gemm_kernel<<<2 * (n/32), 256, 0, stream>>>`, `__launch_bounds__(256, 4)`. In the kernel:
     const int hp = blockIdx.x & 1;          // k half
     const int tile = blockIdx.x >> 1;       // column tile
     const int col0 = tile * BN;
     const int kh = k >> 1;                  // 2048
     const int NC = kh / KC;                 // chunks in this half (32 at KC = 64)
     const int NG = NC >> 1;                 // scale groups in this half (16)
   The weight/scale/x addresses are offset by hp * kh. Scale group index used for the fold is `g = kc >> 1` into a half-local scale array (see 3). Everything else (warp w -> m-tile 16*(w&3), n-group 16*(w>>2), 2 n-tiles, lane gid/tig, fragment sets a/na and b/nb, the two ldmatrix.x4 per k16 step, the B pairs {b0,b1}/{b2,b3}, the byte_perm + sub.rn.f16x2 dequant, `mma_init` on the first chunk of each group and `mma_acc` on the second, the staging maps xpart = lane&7 with the second unit at +64 halves and wcol = t>>3 / wq = t&7, the two `__syncthreads()` per chunk with register-prefetch LDG + STS between them) stays exactly as in round 9.

2) KC = 64 (half a scale group; `mma_init` on even kc, `mma_acc` + fp32 scale fold on odd kc). This halves the x prefetch registers (2 x uint4 instead of 4) which is what lets registers fit 4 resident blocks. Shared becomes `__align__(16) __half sA[64][72]` (9216 B) + `__align__(16) __half sB[32][72]` (4608 B) + `__shared__ float ss[16][34]` (2176 B) = 16.0 KB, so 4 blocks/SM fit (4 x 17.0 KB = 68 KB) and 5 would fit if registers allow.
   Scale staging: `sc = t & 31; for (int g = t >> 5; g < NG; g += 8) ss[g][sc] = __half2float(packed_s[(col0+sc)*ngrp + hp*NG + g]);` - half the scales, coalesced per column, and `ss[kc>>1][scol]` / `[scol+1]` are adjacent so one LDS.64 feeds both.

3) PARTIALS INSTEAD OF y. Replace the epilogue: every block writes its 2 x 4 accumulators (fp32, group scale already applied) to a static scratch buffer, 8 KB per (tile, half):
     __device__ float g_part[2][352][64][32];   // 2 x 352 tiles x 64 rows x 32 cols = 5.6 MB
     g_part[hp][tile][r][scol] = acc[0][0]; ... (8 scalar STG.32, or two STG.64 per row)
   Use `tile < 352` as the guard; no y write in this kernel.

4) SECOND KERNEL `w4a16_reduce_kernel<<<n/32, 256, 0, stream>>>` (same stream, immediately after): for it = 0..7, idx = threadIdx.x + 256*it (0..2047), row = idx >> 5, col = idx & 31:
     y[row*n + col0 + col] = __float2half_rn(g_part[0][tile][row][col] + g_part[1][tile][row][col]);
   Both loads are coalesced 4 B (one warp = one full 128 B tile row) and the store is one 64 B half2 run per warp. This kernel is pure streaming over 5.6 MB read + 1.4 MB written; it must stay under ~6 us.

5) NUMERICS: each half accumulates its own 16 scale groups in fp32 exactly as now (sB = exact integer (q-8) in FP16, tmp[] = one 128-k group in fp32, acc += tmp*scale in fp32); the reduction adds the two fp32 halves and rounds once to FP16. This is the same accuracy class as round 9 (fp32 accumulation over all k, one rounding). Never fold the scale into the FP16 weight.

6) Keep `prepare_w4a16_weights` and the generic fallback untouched; keep the literal kernel name `w4a16_gemm_kernel` for the main kernel. The fast path guard becomes (m <= 64 && n % 32 == 0 && k % 256 == 0 && k >= 128 && n/32 <= 352); otherwise use the fallback.

CHECK BEFORE FINISHING: Registers Per Thread <= 64 (4 blocks/SM), Local Memory Spilling Requests = 0, Block Limit Shared Mem >= 4, achieved occupancy >= 30 warps/SM, dram__bytes_read.sum still ~24 MB in the main kernel, and the main kernel's shared wavefronts still ~8M. If registers force 3 blocks only, drop the double-buffered fragment sets (single a/b set, one ldmatrix A + one ldmatrix B immediately before each pair of mma) before giving up - and if you still cannot get 4 blocks, stop and report rather than shipping a slower kernel. Expected: main kernel 40-50 us + reduction ~5 us, i.e. 0.048-0.056 ms.
