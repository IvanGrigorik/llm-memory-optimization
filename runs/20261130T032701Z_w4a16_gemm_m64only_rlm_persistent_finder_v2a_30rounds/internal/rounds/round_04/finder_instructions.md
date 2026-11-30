
GOAL: remove the per-warp weight load from the inner loop entirely. Round 3 measures 51.3 us / 117.6k cycles: DRAM 50.9 % (22.7 MB read, so 24.8 us of DRAM time), **L1/TEX 60.9 %** (7.19M global-load sectors for 964,896 requests = 7.45 sectors/request, ideal 4, i.e. 230 MB moved through L1 for 22.5 MB of weights), Compute 34 %, IPC 1.15, issue slots 26 %. Stall breakdown per issued instruction (18.57 cycles total): long_scoreboard 6.23, barrier 2.93, math_pipe_throttle 2.48, wait 1.36, mio_throttle 1.16. The per-line samples put 977 + 423 + 329 + 224 on the `deq_pair`/`mma` lines and 823 + 129 on the two `__ldg(wq[nt] + u + 2 / u + 3)` lines: the weight LDG still reaches the consumer too soon, and every warp request wastes half its sectors. Fix both by staging weights through shared memory with `cp.async` from an 8-column-tile-contiguous layout. Tensor pipe is only 18.7 % of peak (1 mma per 2 cycles/SM), so ~9 us of tensor work remains the floor; nothing else in the math changes.

## 1. prepare_w4a16_weights: new packed_w layout (change together with the kernel!)

Keep the round-2/3 nibble-pair interleave bit-for-bit (local nibble t of a source word: t even -> bits 4*(t/2), t odd -> bits 16+4*(t/2)). Only the outer address changes. With `ntiles = n/8`, `nch = k/128`, define
  byte offset = ((gg * ntiles + ti) * 512) + t*64 + gr*8 ,  gg<nch, ti<ntiles, t<8, gr<8
holding 8 B = {word for k = gg*128+16t+0..7, word for k = gg*128+16t+8..15} of column `ti*8+gr`.
Source words for (gg,t,column c): `qweight[c*512 + gg*16 + 2*t]` and `+1`. Total bytes = 32*1376*512 = 22,544,384 = exactly n*k/8*4, so the buffer size is unchanged.
Repack kernel: `grid(n/8, k/128)`, block 64; `t = threadIdx.x>>3`, `gr = threadIdx.x&7`; read the two words of column `blockIdx.x*8+gr`, write 8 B at the formula above (64 threads -> 512 contiguous bytes). The reads are strided but this kernel is untimed. Scale repack (`packed_s[gg*n + c]`) unchanged.

## 2. Main kernel: weights in shared memory, no LDG in the loop

Keep everything from round 3: 138 blocks (`grid(ceil(n/160), 2)`), 640 threads, `__launch_bounds__(640,1)`, warp `w -> rh = w>=10, cg = w-10*rh`, one 16-row x 16-col tile per warp, `float acc[2][4] / gacc[2][4]`, `ldmatrix.x4` + 2 `mma.m16n8k16` per k-step, the fp32 per-128-k scale fold, the epilogue and its predication.

New shared staging (2 stages, 128 k each):
  `extern __shared__ unsigned char wsm[];`  // 2 * 10240 bytes, dynamic
  `__shared__ __half xs[STAGES][32][136];`   // unchanged, 3 stages = 26.1 KB
Static 26.1 KB + dynamic 20 KB = 46 KB < 48 KB, so no `cudaFuncSetAttribute` is needed; launch with `<<<grid, 640, 2*10240, stream>>>`.
Copy per chunk, one 16 B `cp.async.cg` per thread (all 640 threads):
  `ti = min(blockIdx.x*20 + (tid>>5), ntiles-1);`      // clamp for the last block
  `src = (const char*)packed_w + ((std::size_t)gg*ntiles + ti)*512 + (tid&31)*16;`
  `cp_async16(wsm_u32(stage*10240 + tid*16), src);`
so a block streams its 20 tiles as 10 KB contiguous, and a warp's request is 512 contiguous bytes.
Read per (k-step t, n-tile nt): `uint2 q = *(const uint2*)(wsm + stage*10240 + (2*cg+nt)*512 + t*64 + gr*8);` then `b0 = deq_pair(q.x >> (4*m)); b1 = deq_pair(q.y >> (4*m));` — 8 distinct 8-B values per warp = 64 B = 16 banks, 4-lane broadcast, conflict-free. Delete the `wq[]` pointers, the `wA/wB/wC/wD` ring and every `__ldg` in the k loop.

Pipeline, per chunk gg: `cp_wait<1>(); __syncthreads();` -> issue the x copies for chunk gg+1 (threads 0..511, as now) AND the weight copy above for chunk gg+1 -> `cp_commit();` (one group for both) -> run the 8 k-steps from stage `gg&1` -> scale fold -> next chunk. Prologue: copy chunk 0 (x + weights), commit, copy chunk 1, commit, then loop.

## What to keep
The mma/fragment conventions, the nibble-pair decode, the fp32 scale fold through `gacc`, the epilogue mapping, `packed_s` layout, the literal kernel name `w4a16_gemm_kernel`, both interface signatures, `m` unused, `okW = (colBase + 16 <= n)` and the safe-column redirect for loads. Every warp must still execute `cp_commit`, `cp_wait` and `__syncthreads()`; never return early.

Budget: removing long_scoreboard (6.23 of 18.57) and 1.86x of the L1 sector traffic should take 51 us to ~35 us (1.4-1.5x).

PITFALLS
- Repack and kernel must switch layout in the same submission; a mismatch silently corrupts results. Hand-trace lane 5 (gr=1, m=1): its `uint2` must come from `wsm + (2cg+nt)*512 + t*64 + 8` and `b0` must be the pair of columns colBase+1, k = gg*128+16t+2..3.
- 46 KB of shared per block means exactly one block per SM; do not exceed 2*10240 dynamic or the launch fails.
- `uint2` shared reads need 8-B alignment: `t*64 + gr*8` and a 16-B aligned `wsm` base guarantee it (`__align__(16)` on the extern declaration).
- Do not reintroduce a global weight read in the loop, and do not multiply fp16 weights by the scale.
- The last block (blockIdx.x == 68) covers tiles 1360..1379 while only 0..1375 exist: the `min(...)` clamp plus the `okW` epilogue predicate is what keeps it in bounds. Clamp per-thread, not per-block.
- Check `registers_per_thread` stays <= 102 with no local-memory spills after the change.
