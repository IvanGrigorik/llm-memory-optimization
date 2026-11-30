
Round 2 is correct at 0.125 ms and already at the DRAM floor (dram__bytes_read.sum = 23.8 MB, i.e. every weight read exactly once), so the remaining time is pure inefficiency: 96.7 us of GPU time, IPC 1.03/SM, 74.9% of scheduler cycles with no eligible warp, achieved occupancy 39.5% (19 warps/SM of 48). Warp stalls per issued instruction: long_scoreboard 5.25, short_scoreboard 3.16, mio_throttle 3.15, barrier 2.93, wait 1.60. Instruction mix (27.35M warp inst): 1.41M mma, 5.99M shared LDS, 0.54M shared STS, 0.54M global LDG. Tensor pipe is only 18.4% busy, so a busy pipe would be ~18 us. The kernel is latency- and instruction-bound, not bandwidth-bound.

Two root causes: (1) only 344 blocks of 256 threads exist, so just 2.4 blocks/SM are resident (19 warps/SM) - nothing hides latency; (2) 4 shared LDS per mma for the A fragment plus a 36-instruction nibble->half dequant.

MAKE THESE FOUR CHANGES. Keep everything else (prepare_w4a16_weights unchanged, the generic fallback kernel, the literal name `w4a16_gemm_kernel`, sB holding raw (q-8) as FP16 with the scale applied in fp32 to the group accumulator, one __float2half_rn per output, and the epilogue store pattern).

1) DOUBLE THE OCCUPANCY: 512 threads (16 warps) per block instead of 256. Warp `w` = threadIdx.x>>5 owns m-tile (w & 3) and n-tile (w >> 2): rows arow = 16*(w&3), block-local columns nbase = 8*(w>>2). So each warp does ONE n-tile (8 columns) instead of two, and the block still covers 64 rows x 32 columns, grid still n/32 = 344 blocks. Now 5504 warps total = 38.8 warps/SM if 2 blocks fit per SM, so `__launch_bounds__(512)` and keep registers <= 64 (2 blocks/SM = 32 warps/SM). Accumulators: acc[4] + tmp[4] only.

2) KC = 128 instead of 64 (one k-chunk = exactly one 128-weight scale group, so the scale is flushed every chunk unconditionally and there are half as many barriers). Shared: `__align__(16) __half sA[64][136]` (128+8 pad, stride 136 halves = 272 B = 17*16 B), `__half sB[32][136]`, `__half ss[32][33]` -> 28.2 KB/block. Staging with 512 threads per chunk:
   x: 64 rows x 128 halves = 1024 uint4, so 2 uint4 per thread: for i=0,1: e = threadIdx.x + 512*i; row = e>>4; part = e & 15; uint4 from x + row*k + k0 + part*8; store to &sA[row][part*8] (16-B aligned). Zeros for row >= m.
   weights: 4096 nibbles = 512 words = exactly 1 uint32 per thread: col = threadIdx.x & 31, q = threadIdx.x >> 5 (0..15); word = packed_w[(col0+col)*(k/8) + k0/8 + q]; expand to 8 halves (q-8) and store as one uint4 to &sB[col][8*q] (build the 4 words with `__floats2half2_rn` per pair, do NOT call __float2half_rn twice and OR).

3) CUT LDS WITH ldmatrix: replace the 4 per-lane `a0..a3` loads with one `ldmatrix.sync.aligned.m8n8.x4.shared.b16 {a0,a1,a2,a3}, [addr];` per k16 step. The address (compute in a register, needs .u32) for each lane:
   int rr = arow + (lane & 7) + 8*((lane >> 3) & 1);
   int cc = kb + 8*(lane >> 4);
   unsigned addr = __cvta_generic_to_shared(&sA[rr][cc]);
   This yields a0 = rows arow+gid x k 2*tig, a1 = rows +8, a2 = k+8, a3 = both - exactly the m16n8k16 A-fragment order already used, so the mma stays `{%4,%5,%6,%7}` = {a0,a1,a2,a3}. With the 136-half stride the 8 addresses in each phase hit banks 4*row .. +3, so it is conflict free. Keep the B fragment as the two scalar LDS (b0 = &sB[nbase+gid][kb+2*tig], b1 = ...+8), unchanged. If ldmatrix does not compile, fall back to the 4 scalar LDS for A - do not spend the round on it.

4) PIPELINE: (a) prefetch the NEXT chunk's globals into registers (2 uint4 for x, 1 uint32 for weights) issued right after the second `__syncthreads()`, exactly as round 2 does, so the 8 mma cover the load latency; if registers exceed 64 go back to a single-stage prefetch. (b) Double-buffer the fragments inside the chunk: for the 8 k16 steps, load step st+1's fragments (ldmatrix + 2 LDS) BEFORE issuing step st's mma, so the mma never waits on a shared load (this attacks short_scoreboard + wait). Unroll the 8 steps with `#pragma unroll`; do not unroll the 32-iteration chunk loop.

NUMERICS: unchanged from round 2 - sB holds the exact integer (q-8) in FP16, tmp[] accumulates one 128-k group in fp32, then acc += tmp*scale in fp32, single final rounding. Do NOT fold the scale into the FP16 weight (that is exactly what failed the first round-2 submission: -28.984375 vs -29).

EXPECTED: instructions ~27M -> ~14M, warps/SM 19 -> 32, so 96 us -> 45-55 us. Verify with `__launch_bounds__(512)` that Registers Per Thread <= 64 and that two blocks are resident.
