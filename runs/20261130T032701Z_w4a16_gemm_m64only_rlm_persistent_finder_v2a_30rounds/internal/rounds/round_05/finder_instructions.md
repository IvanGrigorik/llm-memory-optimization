
GOAL: halve the dequant ALU per MAC by giving every warp TWO m-tiles, and halve the weight shared-read instructions with 16 B loads. Round 4 measures 36.9 us / 89.5k cycles. DRAM 70.7 % (23.8 MB, floor 24.8 us) is now near the ceiling, but Compute is 46 %: instruction-level per-line samples and the SASS show the dequant stream is SHF + LOP3 + HADD2 per weight word, 96 instructions per warp-chunk (32 words) versus only 16 HMMA; the ALU pipe is at 32 % and `math_pipe_throttle` is the top stall (5.48 of 13.5 warp-cycles per issued instruction), ahead of mio_throttle 2.6. Each decoded word is consumed by 4 m-lanes but used for only 16 mma, because a warp owns just one 16-row m-tile. Give each warp two m-tiles: the same 96 dequant instructions then feed 32 mma, and the block keeps the identical footprint (32 rows x 160 columns) and grid, so DRAM and L2 traffic do not change at all.

## 1. prepare_w4a16_weights: 16 B per (column, k-step pair)  [change together with the kernel]

Keep the nibble-pair interleave and `packed_s[gg*n + c]` exactly as they are. With `ntiles = n/8 = 1376`, `nch = k/128 = 32`, the byte offset of the 16 B block for chunk `gg`, tile `ti`, k-step pair `t2` (0..3), column `gr` (0..7) is
  `((gg * ntiles + ti) * 512) + t2 * 128 + gr * 16`
and it holds the four words of column `ti*8+gr` for k-steps `2*t2, 2*t2+1, 2*t2+2, 2*t2+3`, in that order (each word = the nibble-pair word of that k-step, unchanged). Total size unchanged (22,544,384 B).
Repack kernel: `grid(ntiles, nch)`, block 32, `gr = tid & 7`, `t2 = tid >> 3`; read `qweight[(ti*8+gr)*512 + gg*16 + 8*t2] .. +3` as one `uint4` and store it at the offset above (the 32 threads of a block write 512 contiguous bytes).

## 2. Main kernel: 320 threads, warp = 32 rows x 16 columns

Grid unchanged: `grid(ceil(n/160), 2)` = 138 blocks. Block = 320 threads (10 warps), `__launch_bounds__(320)` only (no min-blocks: 1 block/SM gives 204 registers/thread, do not fight the compiler, but check for spills).
Block tile: rows `32*blockIdx.y` .. +31, columns `blockIdx.x*160 + 16*cg` .. +15 with `cg = threadIdx.x>>5` (0..9).
Warp tile: **2 m-tiles (rows 0..15 and 16..31 of the block) x 2 n-tiles (16 columns)** = 4 mma per k-step, 32 per chunk.
Registers: `float acc[2][2][4], gacc[2][2][4]` (32), `uint a[2][4]`, `uint b[2][2]`, `uint4 q[2]`.

Per k-step t (8 per chunk):
  `uint4 q[nt] = *(const uint4*)(ws + stage*WB + (2*cg+nt)*512 + (t>>1)*128 + gr*16);`  // 8 B/4-lane broadcast, 8 distinct 16 B values = 128 B = 1 wavefront
  `uint w0 = (t&1) ? q[nt].z : q[nt].x, w1 = (t&1) ? q[nt].w : q[nt].y;`
  `b[nt][0] = deq_pair(w0 >> (4*m)); b[nt][1] = deq_pair(w1 >> (4*m));`   // unchanged deq_pair
  `ldm_x4(a[0], ab0 + bo + 32*t); ldm_x4(a[1], ab1 + bo + 32*t);`         // ab1 = ab0 + 16*XS*2 bytes, the second 16-row group
  then `mma16816(gacc[mt][nt], a[mt], b[nt])` for mt,nt in {0,1}x{0,1} = 4 mma.
Load the `uint4` once per `t2 = t>>1` (4 loads per chunk per n-tile, 8 per chunk per warp): hoist the two `t` iterations that share it.

## 3. Staging

- x: unchanged 3-stage `cp.async` (`__shared__ __half xs[3][32][136]`, 26.1 KB), but now 512 chunks of 16 B are copied by 320 threads: `for (i = tid; i < 512; i += 320) { r = i>>4; j = (i&15)*8; cp_async16(dst(i), xrow(r) + koff + j); }`.
- weights: **4 stages** of 10 KB (`WB = 10240`) in dynamic shared, 40 KB; 320 threads copy 10 KB as 640 x 16 B: `for (i = tid; i < 640; i += 320)` with tile `min(blockIdx.x*20 + (i>>5), ntiles-1)` and byte `(i&31)*16`. Total 26.1 + 40 = 66 KB -> keep the existing `cudaFuncSetAttribute` call, one block per SM.
- One `cp_commit` per chunk covering both x and weights; `cp_wait<2>` (3 groups in flight) then `__syncthreads()` at the top of each chunk. Prologue fills 3 chunks.

## Keep unchanged
The nibble-pair decode (`deq_pair`), the mma/fragment conventions and the epilogue mapping, the fp32 per-128-k scale fold through `gacc` (now 16 `fmaf` per warp-chunk), `packed_s`, the literal kernel name `w4a16_gemm_kernel`, both interface signatures, `m` unused, `okW = (colBase + 16 <= n)` plus the clamped tile index, and the rule that every warp executes every `cp.async`/`cp_commit`/`cp_wait`/`__syncthreads()` and never returns early.

Expected: dequant ALU per MAC halves (1920 -> 960 instructions per SM per chunk), weight shared wavefronts halve (320 -> 160), A wavefronts stay at 640, so LSU per SM per chunk goes 960 -> 800 and the ALU pipe 32 % -> ~16 %. Target 27-30 us.

## PITFALLS
- Repack and kernel must switch the 16 B layout in the same submission; hand-trace lane 5 (gr=1, m=1) for k-step 2: it must read the `uint4` at `(2*cg+nt)*512 + 128 + 16` and take `.x/.y` (k-step 2 = 2*1, first half), and its `b[0][0]` must be the pair of columns colBase+1, k = gg*128+32+2..3.
- The two m-tiles need two `ldmatrix.x4` addresses 16 rows apart; the shared row stride stays 136 halves and `xs[3][32][136]` must not change shape.
- 10 warps means less latency hiding than round 4: keep 4 weight stages and let the compiler unroll; if the profile shows long_scoreboard or barrier dominating, do not shrink the pipeline.
- Do not multiply fp16 weights by the scale; do not reintroduce a global weight read in the loop; keep `acc`/`gacc` zeroed before the k loop and `"+f"` on all four mma operands.
- 66 KB of shared needs the `cudaFuncSetAttribute(..., MaxDynamicSharedMemorySize, 40960)` call to still run before the first launch.
