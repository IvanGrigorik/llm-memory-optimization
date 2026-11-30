
GOAL: keep round 5's cheap inner loop but give each SM TWO independent pipelines so barrier and cp.async-wait stalls overlap each other. Round 5 is DRAM-bound: 23.78 MB read (exactly the 22.54 MB of weights plus x, no redundancy), DRAM 72.1 %, while ALU is only 15.7 %, LSU 27.1 %, L1 34.5 %, tensor 24.6 %, IPC 0.87. It has the instruction count of round 4 beaten by 41 % (10.0M vs 17.1M) and yet the time is identical (36.26 vs 36.93 us) because the stalls are structural: math_pipe_throttle 4.04, barrier 2.11, wait 1.48 of 11.47 warp-cycles per issued instruction, with 10 warps in ONE block per SM, so every `__syncthreads()` and every `cp.async.wait_group` idles the whole SM. Split the same work into two 5-warp blocks per SM (276 blocks): identical math, two barriers, two cp.async streams, so one block's barrier overlaps the other block's copies and mma.

## 1. prepare_w4a16_weights: UNCHANGED
Keep round 5's layout bit-for-bit (`((gg*ntiles + ti)*512) + t2*128 + gr*16`, nibble-pair interleave, `packed_s[gg*n + c]`). Do not touch the repack kernels.

## 2. Main kernel: same warp tile, half-size block, twice the blocks

Launch: `grid(ceil(n/80), 2)` = 138 x 2 = **276 blocks**, block = **160 threads (5 warps)**, `__launch_bounds__(160, 2)` (register budget 204/thread; round 5 used 87, so this is not a constraint - but 2 blocks/SM must actually fit: shared memory per block must be <= 50 KB).
Block tile: rows `32*blockIdx.y` .. +31 (unchanged), columns `blockIdx.x*80 + 16*cg` with `cg = threadIdx.x>>5` (0..4).
Warp tile: **unchanged from round 5** - 2 m-tiles x 2 n-tiles = 32 rows x 16 columns, `float acc[2][2][4]`, `float gacc[2][2][4]`, `uint4 q[2]` (16 B per k-step pair per n-tile), 2 `ldmatrix.x4` and 4 `mma.m16n8k16` per k-step, `deq_pair` unchanged, fp32 per-128-k scale fold unchanged, epilogue mapping unchanged.

## 3. Shared memory and pipeline (this is the change)

Keep 128-k chunks (32 chunks, one scale group each) and one commit group per chunk, but size the stages so two blocks fit per SM:
  `__shared__ __half xs[3][32][136];`      // 3 stages x 8 KB (unchanged shape, 3 instead of 4)
  dynamic weights: `3 * 5120` bytes          // 3 stages x 10 tiles x 512 B
  total 24.6 + 15.4 = 40 KB per block -> 2 blocks = 80 KB < 101 KB.
`cp_wait<2>()` + `__syncthreads()` at the top of each chunk, prologue fills 2 chunks, then one `cp.async` group per chunk covering x (512 x 16 B) and weights (640 x 16 B) issued by the 160 threads in strides (`for (i = tid; i < 512; i += 160)` and `for (i = tid; i < 640; i += 160)`), tile index clamped with `min(blockIdx.x*10 + (i>>5), ntiles-1)`.
Drop the `cudaFuncSetAttribute` call only if you keep dynamic shared <= 48 KB per block; with 15,360 B it is under the default 48 KB limit, so a plain `<<<grid, 160, 15360, stream>>>` is enough - remove the static-flag attribute code and the 40 KB request.

## What must stay
`deq_pair`, the mma/fragment conventions, the epilogue, `packed_s`, the literal kernel name `w4a16_gemm_kernel`, both interface signatures, `m` unused, `okW = (colBase + 16 <= n)` with the safe-column redirect for loads, and the rule that every warp executes every `cp.async`/`cp_commit`/`cp_wait`/`__syncthreads()` and never returns early. The last column tile (blockIdx.x == 137) has only cg = 0,1,2 in range; predicate them, do not branch out.

Expected: the same 10.0M instructions and 23.8 MB of DRAM traffic, but barrier (18 %) and wait (13 %) stalls roughly halve and math_pipe_throttle improves because the SMSPs see warps from two blocks. Target 31-33 us (1.1-1.15x).

## PITFALLS
- Two blocks per SM is the whole point: verify in the profile that `Achieved Active Warps Per SM` is ~10 AND `Block Limit Shared Mem` >= 2. If the shared allocation rounds up past 50 KB you get 1 block/SM and no gain.
- 276 blocks on 142 SMs leaves 8 SMs with a single block; do not try to fix that balance this round.
- Do not enlarge the warp tile back to 2 m-tiles x 2 n-tiles with 10 warps in one block (that is exactly round 5, 36.3 us) and do not shrink it to 1 m-tile (that doubles the dequant ALU per mma, round 4).
- Keep the x shared row stride at 136 halves and the 16 B alignment of every cp.async destination.
- Do not multiply fp16 weights by the scale; keep `acc`/`gacc` zeroed before the k loop and `"+f"` on all four mma operands.
