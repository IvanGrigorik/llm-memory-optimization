
GOAL: keep round 2's mma math but double the latency-hiding capacity and kill the weight-load dependency stall. Round 2 measures 80.6 us / 211.6k cycles: tensor pipe only 18.87 % of peak, Compute 18.87 %, DRAM 32 %, L1 16.5 %, issue 10.5 %, but `long_scoreboard` = 15.93 of 22.27 warp-cycles-per-issued-instruction (71 % of all stall time) and 85 % of the per-line warp-stall samples sit on the two `deq_pair` lines (183/184), i.e. warps wait on the weight `__ldg` whose result they consume one instruction later. Eligible warps 0.13, only 9.96 active warps/SM, 74 registers. So: (a) more warps, (b) fewer/wider weight loads, (c) a real software pipeline on the weights.

## 1. prepare_w4a16_weights: one indexing change only

Keep the round-2 nibble-pair interleave exactly (t even -> bits 4*(t/2), t odd -> bits 16+4*(t/2), so `lop3 0xEA` + `sub.f16x2` still yields half2(w[2m], w[2m+1])). Only make a column's k-steps contiguous:
  OLD: packed_w[(g16*n + c)*2 + p]
  NEW: packed_w[((std::size_t)c * G16 + g16)*2 + p],  G16 = k/16 = 256
so a column owns 2048 contiguous bytes and one `uint4` covers two consecutive k16-steps of one column. Repack kernel: one thread per (c, g16), same 8 B store, `blockIdx.x` walks c. Scale repack unchanged.

## 2. Main kernel: 20 warps per SM instead of 10

Same grid: `grid(ceil(n/160), 2)` = 138 blocks, but **block = 640 threads (20 warps)**, `__launch_bounds__(640, 1)` (register budget 102/thread; round 2 used 74, stay under 102 and check for spills). Block still covers 32 rows x 160 columns; shared x staging unchanged (`__shared__ __half xs[STAGES][32][136]`, 3 stages = 26 KB, fits).
Warp mapping (the change): `w = threadIdx.x>>5`, `rh = (w >= 10)`, `cg = w - 10*rh`; warp covers rows `32*blockIdx.y + 16*rh` .. +15 and columns `colBase = blockIdx.x*160 + 16*cg` .. +15.
So each warp is exactly round 2's tile: 1 m-tile (16 rows) x 2 n-tiles (16 cols), `float acc[2][4]`, `float gacc[2][4]`, 1 `ldmatrix.x4` per k-step feeding 2 mma, 2 mma per k-step. Keep the fragment conventions, the mma call, the epilogue mapping and the fp32 per-128-k scale fold byte-for-byte as they are.

## 3. Weight loads: 16 B per lane per 2 k-steps, pipelined 2 steps ahead

Per n-tile, per lane: `uint4 q = __ldg((const uint4*)(packed_w + ((std::size_t)(colBase + 8*nt + gr) * G16 + 2*t)*2));` gives steps 2t and 2t+1 -> `b[nt][0]=deq_pair(q.x>>4m); b[nt][1]=deq_pair(q.y>>4m); bNext[nt][0]=deq_pair(q.z>>4m); bNext[nt][1]=deq_pair(q.w>>4m);`
Address is 16-B aligned because (c*256 + 2t) is even. Per warp request = 8 distinct columns x 16 B = 8 sectors but only 1 instruction per 2 steps (round 2 issued 2 LDG per step, 2.77M requests total) -> ~4x fewer load instructions.
Pipeline (this is the point of the round): before the chunk loop load the step-0 uint4 of both n-tiles into `uint4 w0[2], w1[2]`; inside the chunk, at iteration t, issue the load for step t+1 (`t+1 < 8`; else reload for the next chunk's step 0) into the *other* register pair, then do dequant+ldmatrix+mma for step t from the current pair, then swap. The LDG must be issued at least 4 k-steps before its use, i.e. never `q` immediately followed by `deq_pair(q)` as in round 2. Registers: 2 nt x 2 uint4 = 16 -> total ~76-90, still under 102.

## 4. Staging threads

512 of the 640 threads copy one 16-B chunk each per stage (`i = tid; if (i < 512)`, `r = i>>4`, `j = (i&15)*8`), one `cp.async.cg` + commit per stage as in round 2. Every warp must execute `cp_commit`, `cp_wait` and `__syncthreads()`; only the copy itself is guarded.

## Tail block
n = 11008 = 68*160 + 128, so in block 68 only cg = 0 is in range (16 valid columns): predicate the weight loads (zero uint4) and the epilogue with `okW = (colBase < n)`, but still run every `cp.async`/commit/wait/`__syncthreads`. Never return early.

Budget: 9.9k mma per SM, tensor pipe measured at 18.87 % -> ~35 us if the stalls go away; DRAM 26 us, L2 ~22 us. Target 45-50 us (1.6-1.8x over round 2).

PITFALLS
- The repack and the kernel must switch the layout in the same submission; a mismatch silently corrupts results. Hand-trace lane 0 and lane 5 as in round 2 before submitting.
- Do not change the nibble-pair interleave or the mma/B-fragment conventions: only the outer index (g16*n + c) -> (c*G16 + g16) changes.
- Never multiply fp16 weights by the scale; the scale stays fp32 and is folded once per 128-k group through `gacc`.
- 640 threads means 20 warps: do not leave `__launch_bounds__(320)`; also verify `Block Limit Registers >= 1` and no local-memory spills in the profile.
- Keep the literal kernel name `w4a16_gemm_kernel`, both interface signatures, and `m` unused.
