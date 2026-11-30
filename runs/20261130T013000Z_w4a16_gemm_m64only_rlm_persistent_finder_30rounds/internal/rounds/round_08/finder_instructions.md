
Round 7 (0.0876 ms) is SLOWER than round 6 (0.0817 ms) even though it is a strictly better kernel in every throughput metric: issued instructions 10.91M -> 9.94M, shared wavefronts 9.60M -> 7.12M, shared-store bank conflicts 1.45M -> 0.125M, registers 68 -> 58. What it broke is LATENCY OVERLAP. Stalls went from mio_throttle 39.5% / barrier 14.4% / long_scoreboard 9.1% to long_scoreboard 47.8% / barrier 30.1%, warp cycles per issued instruction 26.5 -> 46.7, eligible-warp cycles 16.9% -> 10.3%. Cause: round 7 issues `cp.async.cg` and then does `cp.async.commit_group; cp.async.wait_group 0;` immediately, so the x global load has zero slack, and it still pays TWO `__syncthreads()` per chunk.

So keep round 7's diet and fix the pipeline. Build on round 7 and make exactly these changes.

1) KC = 64 (half a scale group) and DOUBLE-BUFFER shared so that the x load issued for chunk k+1 lands during the whole compute of chunk k. This is the whole point of the round.
     __shared__ __align__(16) __half sA[2][64][72];   // [stage][row][kk]   18432 B
     __shared__ __align__(16) __half sB[2][32][72];   // [stage][col][kk]    9216 B
     __shared__ float ss[32][33];                     //                    4224 B
   = 31.1 KB/block (+1.02 KB driver) so 3 blocks/SM still fit; keep `__launch_bounds__(256, 3)` and keep registers <= 58.

2) ONE BARRIER PER CHUNK, cp.async prefetch depth 1. Exact loop order (this ordering is what makes it correct AND overlapped - follow it literally):
     prologue:  issue cp.async.cg for chunk 0 into sA[0]; commit_group;
                issue cp.async.cg for chunk 1 into sA[1]; commit_group;   // 2 groups in flight
                pw = LDG weight word of chunk 0;  STS deq(pw) -> sB[0];  pw = LDG weight word of chunk 1;
     iteration kc = 0 .. NC-1:
        cp.async.wait_group 1;      // the group for chunk kc has landed, chunk kc+1 still in flight
        __syncthreads();            // sB[kc&1] visible, and chunk kc-1's reads of stage (kc+1)&1 are done
        if (kc + 2 < NC) { issue cp.async.cg for chunk kc+2 into sA[kc&1]; commit_group; }
        STS deq(pw) -> sB[(kc+1)&1];  pw = LDG weight word of chunk kc+2 (clamped index, no branch);
        compute chunk kc from sA[kc&1] and sB[kc&1];
   Buffer safety: at iteration kc you write stage (kc+1)&1, which chunk kc-1 read, and chunk kc-1's compute ended before this iteration's barrier. The x load for chunk kc+1 therefore has one full chunk of compute as slack, and the weight LDG has two. Do NOT put a `wait_group 0` right after the commit, and do NOT keep the second `__syncthreads()`.
   The prologue's two commits mean the first iteration waits with `wait_group 1`; if you prefer symmetry, use `wait_group 0` in the prologue iteration and `wait_group 1` afterwards.

3) STAGING MAPS (KC=64). x: 64 rows x 64 halves = 8192 B per chunk = 2 x 16 B per thread; for i = 0,1: e = t + 256*i; row = e >> 3; part = e & 7; src = x + row*k + k0 + part*8, dst = &sA[st][row][part*8]; pass src-size 0 when row >= m (zero fill), no pre-zeroing loop. Weights: one uint32 per thread, col = t & 31, q = t >> 5, word = packed_w[(col0+col)*kwords + (k0>>3) + q], one uint4 store to &sB[st][col][8*q] - this is the map that already gave 0.125M conflicts, keep it.
   The k chunk for stage st is k0 = (kc) * 64; make the two stage addresses constants computed once (`sa0 = cvta(&sA[0][0][0])`, `sa1 = ...`, and `sa = (kc&1) ? sa1 : sa0`, same for sB) so the address cost stays at ~2 instructions per chunk.

4) KEEP from round 7, unchanged: the two named fragment register sets (a0..a3/b0..b3 and na0..na3/nb0..nb3) with the fully unrolled 8-step ldmatrix+mma sequence and no runtime-indexed fragment arrays; the B operand pairs {b0,b1} / {b2,b3}; the zero-C `mma_init` on the first chunk of each 128-k group and `mma_acc` on the second (KC=64 means group index g = kc >> 1, flush `acc += tmp * scale` in fp32 when (kc & 1)); the byte_perm + `sub.rn.f16x2` dequant; the shared row strides 72 (do not change them - the ldmatrix pattern depends on them); the epilogue; `prepare_w4a16_weights`; the fallback kernel; the literal kernel name.

5) Numerics are unchanged: sB holds the exact integer (q-8) in FP16, tmp[] accumulates one 128-k group in fp32, acc += tmp*scale in fp32, one final __float2half_rn. Never fold the scale into the FP16 weight.

CHECK BEFORE FINISHING: Local Memory Spilling Requests = 0; Registers Per Thread <= 58; Block Limit Shared Mem >= 3; achieved occupancy >= 18 warps/SM; dram__bytes_read.sum still ~23.8 MB; long_scoreboard and barrier should both drop sharply and time should go 71.6 us (round 6) -> 50-58 us. If shared memory does not fit 3 blocks, store `ss` as __half[32][33] (saves 2.1 KB) rather than shrinking sA/sB.
