
Round 10 (0.125 ms) is a clear regression and it teaches the decisive lesson: with 34.4 achieved warps/SM (up from 18.2) the MAIN kernel alone got SLOWER, 83.7 us vs round 9's 66.4 us, and the reduce kernel added ~40 us on top. So this kernel is NOT latency-starved - it is limited by L1/LSU throughput, and every extra block re-reads the whole x matrix. Measured x traffic through the L2->L1 crossbar: round 9 = 198 MB with 344 blocks, round 10 = 266 MB with 688 blocks (each block reads 64 rows x 4096 halves = 512 KB). x sectors are ~45% of all L1 sectors. Adding blocks or splitting k makes it worse; go the other way.

BUILD ON ROUND 9 (0.0829 ms, 66.4 us) and make ONE structural change: DOUBLE THE COLUMN TILE to 64 columns per block, so there are 172 blocks instead of 344 and x is read 172 times instead of 344 times (198 MB -> ~99 MB of L1 read traffic), while the same 2752 warps are still all resident. Nothing else changes.

EXACT SPEC
- Grid: `w4a16_gemm_kernel<<<n / 64, 512, 0, stream>>>` (n = 11008 -> 172 blocks), `__launch_bounds__(512, 2)`. 172 blocks <= 142 SMs x 2 resident slots, so every block starts at t = 0 and all 2752 warps are resident. Registers must be <= 64 (2 blocks x 512 threads = 1024 threads/SM).
- Threads: 512 = 16 warps. lane = t & 31, wrp = t >> 5 (0..15), gid = lane >> 2, tig = lane & 3.
  Warp tile is unchanged from round 9: arow = 16 * (wrp & 3) (4 warp-rows), nbase = 16 * (wrp >> 2) (4 warp-columns, 0/16/32/48), two n-tiles nt = 0,1 at block-local columns nbase + 8*nt + gid. Accumulators acc[2][4] and tmp[2][4], same as round 9.
- col0 = blockIdx.x * 64.
- Shared (round 9 layout, wider sB and ss):
    __shared__ __align__(16) __half sA[64][136];    // x tile, one 128-k chunk     17408 B
    __shared__ __align__(16) __half sB[64][136];    // 64 columns of (q-8)         17408 B
    __shared__ float ss[64][33];                    // [column][scale group]        8448 B
  = 43.3 KB/block, 2 blocks/SM (86.6 KB + 2 KB driver < 100 KB). If that does not fit, store ss as __half[64][33] (4224 B, convert on load).
- KC stays 128 (one 128-weight scale group per chunk, 32 chunks, the fp32 scale fold once per chunk, `mma_init` zero-C mma on the first chunk of each pair... note: with KC = 128 the group IS the chunk, so every chunk is `mma_init` on its first k16 step and `mma_acc` on the remaining 7).
- Staging per chunk with 512 threads (both are exactly 2 units per thread - keep these maps, they measured conflict free):
    x: for i = 0,1: e = t + 512*i; row = e >> 3 (0..63); part = e & 7; src = x + row*k + k0 + part*8; dst = &sA[row][part*8] (uint4 load, uint4 store). 8 consecutive lanes = 128 B of one row, both global and shared.
    weights: col = t >> 3 (0..63), q = t & 7; two words at q and q+8 of packed_w[(col0+col)*kwords + (k0>>3) + q]; two uint4 stores at &sB[col][8*q] and &sB[col][8*q + 64]. 8 lanes read one 32 B sector of a column.
    scales: sc = t & 63, g = t >> 6 stepping by 8, `ss[sc][g] = __half2float(packed_s[(col0+sc)*ngrp + g])`, staged once before the k loop.
- Keep everything else from round 9 verbatim: the two named fragment register sets if they fit in 64 registers, otherwise the single a/b set with one ldmatrix A + one ldmatrix B immediately before each pair of mma (round 10 measured 48 registers that way - prefer this if you must choose); the ldmatrix address formulas; the B operand pairs {b0,b1}/{b2,b3}; the byte_perm + `sub.rn.f16x2` dequant; the two `__syncthreads()` per chunk with register-prefetch LDG + STS between them; the per-column scale fold `acc += tmp * scale` in fp32; the epilogue with one __float2half_rn per output; `prepare_w4a16_weights`; the fallback kernel; the literal kernel name.
- Fast-path guard: m <= 64 && n % 64 == 0 && k % 128 == 0 && k >= 128; else the fallback.
- The weight rows in sB are 64 now: check that the ldmatrix B pattern (`brr = nbase + 8*(lane>>4) + (lane&7)`, `bcc = 8*((lane>>3)&1)`) still gives conflict-free wavefronts with the 136-half stride - it is the same formula as round 9, only nbase now reaches 48, so it is fine.

NUMERICS unchanged: sB holds the exact integer (q-8) in FP16, tmp[] is one 128-k group in fp32, acc += tmp*scale in fp32, one final rounding. Never fold the scale into the FP16 weight.

DO NOT: split k, raise the block count above 344, add a second kernel or a partials buffer, use cp.async, or use named barriers. Each of those already lost a round.

CHECK BEFORE FINISHING: Registers Per Thread <= 64, Local Memory Spilling Requests = 0, 2 blocks resident (Block Limit Shared Mem >= 2 and Block Limit Registers >= 2), dram__bytes_read.sum ~23.8 MB, and in the profile the L2->L1 read bytes should fall from 198 MB to ~100 MB with l1tex__throughput dropping from 71%. Expected 66.4 us -> 45-55 us. If registers force 1 block per SM, drop to single-buffered fragments and, if still short, KC = 64 (shared 22 KB) rather than reverting the column tile.
