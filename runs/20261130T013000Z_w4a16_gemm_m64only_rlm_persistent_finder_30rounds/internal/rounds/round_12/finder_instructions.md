
Round 11 (0.0860 ms) is a small regression: the L1 win was real (L2->L1 read bytes 198 MB -> 113 MB, l1tex throughput 71% -> 39.7%) but it bought nothing because the kernel is not L1-bound; it is bound by warp-level latency at a fixed ~20 warps/SM. Warps in flight are exactly (m/16) x (n/8) / 2 = 2752 (19.4/SM) for ANY tiling with a 16-row x 16-column warp tile, and both attempts to add warps (k-split, round 10) made it slower. So stop changing the structure.

BUILD ON ROUND 9 (0.0829 ms, 66.4 us, 9.36M instructions) and spend this round purely on the per-chunk instruction stream: 106 instructions per warp-chunk of which ~19 are the nibble dequant, 16 are ldmatrix, 16 are mma, ~8 are address arithmetic the compiler recomputes every chunk, and ~6 are IADDs feeding the ldmatrix offsets. Cut that overhead; keep the tiling, KC = 128, the grid, the two barriers, the staging maps and the numerics EXACTLY as they are.

1) DEQUANT: 13 -> 11 instructions per word. Drop the intermediate `p0`/`p1` permutes - go straight from the two masked words to the four output words:
     const unsigned int even = v & 0x0F0F0F0Fu;          // LOP3
     const unsigned int odd  = (v >> 4) & 0x0F0F0F0Fu;   // SHF + LOP3
     o0 = __byte_perm(even, C, 0x4040);   // bytes (0x64, n0, 0x64, n1) = (1024+n0) | (1024+n1)<<16
     o1 = __byte_perm(even, C, 0x4242);   // (0x64, n2, 0x64, n3)
     o2 = __byte_perm(odd,  C, 0x4040);
     o3 = __byte_perm(odd,  C, 0x4242);
     then the four `sub.rn.f16x2 %0, %0, 0x64086408` (1032). Verify the selector: byte 0 of the result must be C.b0 = 0x64 and byte 1 must be even.b0 = n0. Keep the exactness argument unchanged (0x6400|v is exactly 1024+v, Sterbenz).

2) ADDRESS ARITHMETIC: the profiler attributes ~2 instructions per warp-chunk to each of the `threadIdx.x`, `xrow`, `wcol`, `nbase`, `scol` lines, i.e. the compiler rebuilds shared and global addresses inside the loop. Hoist every one of them into a register before the k loop and inside the loop use ONLY `+=` on 32-bit values:
   - one `unsigned aaddr` and one `unsigned baddr` advanced by KC*2 bytes per chunk (2 IADDs), instead of `aaddr + off` per ldmatrix;
   - the four staging addresses as `unsigned sa0, sa1, sw0, sw1` (shared, 32-bit) advanced by 2 x KC bytes per chunk;
   - the two global x pointers (64-bit) advanced by KC/2 elements, and one 32-bit weight word index.
   Total address updates in the loop: <= 8 instructions.

3) ldmatrix/STS OFFSETS AS PTX IMMEDIATES: write the 8 A ldmatrix and the 8 B ldmatrix as immediate-offset forms so no IADD feeds them:
     asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4+32];" ...)
   using offsets +0, +32, +64, +96 for the four k16 steps. Same for the `st.shared.v4` if you use inline asm there.

4) PREFETCH DEPTH: weights come from DRAM (cold, ~600-800 cycles) and x mostly from L2. Keep x one chunk ahead, but make the two weight words TWO chunks ahead (2 extra registers, prefetch buffer of 2 x 2 words). Round 6's data shows long_scoreboard at ~9%; this is the cheap way to remove the DRAM-latency part of the barrier stall (21% in round 9).

5) Use round 6's clamped prefetch index (`onext = min(kc + 1, NC - 1)` or the 2-deep equivalent) instead of round 9's peeled last iteration - round 6 measured slightly faster with the clamp and it keeps the loop body smaller.

6) REGISTERS: target <= 72. If you exceed it, drop the double-buffered fragment sets to a single `a0..a3`/`b0..b3` set loaded immediately before each mma pair (round 11 measured 64 registers that way with no loss).

DO NOT change: BN = 32, KC = 128, grid = n/32 = 344, 256 threads, `__launch_bounds__(256, 3)`, the two `__syncthreads()` per chunk, the staging maps (xpart = lane&7 with the second unit at +64 halves; wcol = t>>3, wq = t&7), the shared row strides 136, the ldmatrix address formulas, the B operand pairs {b0,b1}/{b2,b3}, the fp32 group-scale fold, the epilogue, `prepare_w4a16_weights`, the fallback kernel, the literal kernel name. Do not use cp.async, named barriers, k-splitting, partials buffers or a second kernel - each of those already lost a round.

NUMERICS: unchanged - sB holds the exact integer (q-8) in FP16, tmp[] is one 128-k group in fp32, acc += tmp*scale in fp32, one final __float2half_rn. Never fold the scale into the FP16 weight.

CHECK BEFORE FINISHING: issued instructions should fall from 9.36M to <= 8.3M, Registers Per Thread <= 72, Local Memory Spilling Requests = 0, dram__bytes_read.sum ~23.8 MB, and long_scoreboard + barrier together should be below 25% of samples. Expected 66.4 us -> 58-63 us.
