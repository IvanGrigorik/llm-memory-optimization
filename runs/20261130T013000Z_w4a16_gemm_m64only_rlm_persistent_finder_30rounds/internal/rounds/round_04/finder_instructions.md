
Round 3 is correct at 0.0922 ms (79.6 us GPU time). The profile says the bottleneck has moved: the dominant warp stall is now **mio_throttle (25.1k of ~72k samples, 35%)**, then barrier 9.9k (14%), wait 6.9k, not_selected 6.7k, long_scoreboard 5.4k (7.6%), math_pipe_throttle 3.7k, short_scoreboard 2.5k. MIO throttle means the shared-memory/LSU instruction queue is full: shared-memory wavefronts are 10.96M for only 1.41M mma (7.8 wavefronts per mma) and L1/LSU is 60% busy while the tensor pipe is only 26% busy. Shared loads are 3.17M instructions (3 per mma: 1 ldmatrix + 2 scalar LDS), stores 2.13M wavefronts (1.4M of it re-staging x, which every one of the 344 blocks does in full). Adding warps alone will not fix this - cut shared traffic per mma.

FIVE CHANGES. Keep all numerics exactly as round 3 (sB holds the exact integer (q-8) in FP16, tmp[] accumulates one 128-k group in fp32, acc += tmp*scale in fp32, one final __float2half_rn; never fold the scale into the FP16 weight - that is what failed the first round-2 submission). Keep prepare_w4a16_weights, the generic fallback, the literal name `w4a16_gemm_kernel`, the epilogue, and the register prefetch of the next chunk.

1) TWO n-TILES PER WARP, 256 threads (8 warps), block tile still 64 rows x 32 columns, grid still n/32 = 344 blocks.
   warp w = threadIdx.x>>5: m-tile arow = 16*(w & 3), n-group base nbase = 16*(w >> 2); the warp owns n-tiles nt=0,1 at block-local columns nbase+8*nt + gid. lane: gid = lane>>2, tig = lane&3 (unchanged).
   Accumulators acc[2][4] + tmp[2][4]. The A fragment is now loaded ONCE per k16 step and used by BOTH mma, which cuts shared wavefronts per mma from 7.8 to 4.0 (compute 8.8M -> 5.6M).

2) ONE ldmatrix.x4 FOR THE B FRAGMENTS OF BOTH n-TILES. sB is [col][kk] just like sA is [row][kk], so the same formula gives all four B registers in one instruction (4 wavefronts, same as the 4 scalar LDS it replaces, but 1 instruction instead of 4):
   int brr = nbase + (lane & 7) + 8*((lane >> 3) & 1);
   int bcc = kb + 8*(lane >> 4);
   ldmatrix.sync.aligned.m8n8.x4.shared.b16 {b0,b1,b2,b3}, [__cvta_generic_to_shared(&sB[brr][bcc])];
   -> b0,b1 = n-tile 0 (k, k+8), b2,b3 = n-tile 1. mma nt=0 uses {b0,b1}, nt=1 uses {b2,b3}.
   A stays one ldmatrix.x4 with rr = arow + (lane&7) + 8*((lane>>3)&1), cc = kb + 8*(lane>>4).
   So per k16 step: 2 ldmatrix + 2 mma = 4 instructions (was 1 + 2 + 2 = 5, and 8 wavefronts instead of 12).

3) KC = 64 again (half a scale group, exactly as round 2 handled it: flush the group into acc when (kc & 1)). Shared: sA[64][72], sB[32][72], ss[32][33] = 15.6 KB/block, which lets 5 blocks/SM be resident. Put `__launch_bounds__(256, 5)` on the kernel (register cap 51) and call `cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100)` once (static bool guard) so the carveout allows 5 blocks. Expect ~40 warps/SM instead of 27.4, and 5-way block overlap so barriers stop idling the SM.
   Staging per chunk with 256 threads: x = 2 uint4/thread (e = t + 256*i, row = e>>3, part = e&7, from x + row*k + k0 + part*8 into &sA[row][part*8]); weights = exactly 1 uint32/thread (col = t & 31, q = t >> 5, word = packed_w[(col0+col)*kwords + k0/8 + q], stored as one uint4 to &sB[col][8*q]).

4) STOP ZEROING tmp. For the first mma of each 128-k group use a separate zero operand instead of the accumulator, so the 8 MOVs per group disappear:
   const float z = 0.f;
   asm volatile("mma.sync...f32 {%0,%1,%2,%3}, {...}, {...}, {%8,%8,%8,%8};" : "=f"(tmp[nt][0]),... : ..., "f"(z));
   and use the "+f" form (accumulate) for the second chunk of the group. That is 8 MOVs x 32 groups x 8 warps x 344 blocks saved (~1.4M instructions).

5) CHEAPER DEQUANT (nibble -> FP16 without I2F/F2F). For a nibble v in 0..15, the half with bit pattern 0x6400|v is exactly 1024+v (integers <= 2048 are exact in FP16), so __hsub2 by 1032.0h gives v-8 exactly. Build the half2 with byte permutes:
   unsigned even = pw & 0x0F0F0F0Fu, odd = (pw >> 4) & 0x0F0F0F0Fu;
   unsigned p = __byte_perm(even, odd, 0x4040);            // byte0 = nibble 2i, byte1 = nibble 2i+1
   unsigned hv = 0x64006400u | (p & 0x000000FFu) | ((p & 0x0000FF00u) << 8);
   half2 h = __hsub2(__ushort2half2_rn(...)/* reinterpret hv as half2 */, __half2{1032.f,1032.f});
   then write __half2_as_uint(h) into the output words (2 uint32 per pw, 4 total for 8 nibbles).
   Both operands are exact and Sterbenz applies (1024+v and 1032 are within a factor of 2), so the result is exact. This is ~16 instructions per 8 nibbles instead of ~32 (the I2F/F2F path was 5.1M instructions in round 3). If it does not compile cleanly, keep the old __float2half_rn path - do not lose the round over it.

NUMERICS ARE UNCHANGED, so the round-2/3 correctness argument still holds.

CHECKS before you finish: Local Memory Spilling Requests must stay 0 (if 51 registers is too tight, drop to `__launch_bounds__(256, 4)` rather than spilling); achieved occupancy should be >= 32 warps/SM; shared-memory wavefronts should fall from 10.96M toward ~7M and mio_throttle should no longer dominate. Expected time 79.6 us -> 45-55 us.
