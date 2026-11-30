
Round 6 is correct at 0.0817 ms (71.6 us) but only 1.4% faster than round 4, so the ~46% instruction overhead it removed was not the whole story. Profile: 10.91M issued instructions for 2752 warps x 32 chunks = 123.6 instructions per warp-chunk, 17.1 warps/SM achieved (grid 344 blocks = 2.42 blocks/SM, so occupancy is grid-capped and 3 resident blocks are already enough), IPC 0.17/scheduler, 83% of cycles with no eligible warp, warp cycles per issued instruction 26.5. Stalls: mio_throttle 39.5%, barrier 14.4%, short_scoreboard 12.8%, long_scoreboard 9.1%, wait 8.1%. Shared wavefronts 9.60M, of which 5.99M load and 3.58M store with 1.45M bank conflicts on the stores.

Do NOT change the tiling, KC, the grid, the numerics or the launch geometry. This round is a pure instruction-count and register-pressure diet on round 6's kernel. Target: 124 -> 85 instructions per warp-chunk.

1) KILL ~16 REGISTER COPIES PER CHUNK (the biggest single win). Per-line counters show 15 instructions attributed to the `mma` lines (8 mma exist), 9 on the ldmatrix-B line (4 exist) and 8 on the ldmatrix-A line (4 exist): the compiler is inserting MOVs because `fa[2][4]` / `fb[2][4]` are indexed with a runtime buffer number `b = st & 1`, so the fragments cannot live in fixed registers. Fix: delete the double-buffered arrays and the `buf`/`b` parameters. Declare two explicit register sets and write the 4 k16 steps as an unrolled sequence with no dynamic index:
     unsigned int a0,a1,a2,a3,b0,b1,b2,b3;        // current step
     unsigned int na0,na1,na2,na3,nb0,nb1,nb2,nb3; // next step
     ldmatrix A -> {a0..a3} at aaddr+0 ; ldmatrix B -> {b0..b3} at baddr+0
     ldmatrix A -> {na*} at aaddr+32 ; ldmatrix B -> {nb*} at baddr+32
     mma step0 with {a*, b*}  (two mma, nt=0 and nt=1, B operands {b0,b1} and {b2,b3})
     ldmatrix A -> {a*} at aaddr+64 ; ldmatrix B -> {b*} at baddr+64
     mma step1 with {na*, nb*}
     ldmatrix A -> {na*} at aaddr+96 ; ldmatrix B -> {nb*} at baddr+96
     mma step2 with {a*, b*} ; mma step3 with {na*, nb*}
   i.e. strictly alternate the two named sets, never index them. The B operands must be the consecutive pairs {b0,b1} and {b2,b3} as in round 6 (the baddr order that round 6 introduced is correct - keep it). If the compiler still emits copies, fall back to a single set (no double buffering): one ldmatrix A + one ldmatrix B immediately followed by the 2 mma, per step.

2) MOVE THE x STAGING TO cp.async (removes 4 LDG + 4 STS per warp-chunk and 16 live registers, which is what keeps 68 registers): for i=0,1 issue
     asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(saddr_i), "l"(xptr_i), "r"(bytes_i));
   with bytes_i = 16 when the row is < m and 0 otherwise (zero fill), then `cp.async.commit_group;` and immediately `cp.async.wait_group 0;` before the second `__syncthreads()` of the chunk (no gap, no half-barrier - this is what made round 5 slow, do not repeat it). xptr_i are 64-bit pointers advanced by KC/2 elements per chunk. Keep the weight words on the manual path (they need `deq`).

3) REMOVE THE TAIL BRANCH: peel nothing, just clamp the prefetch offset, so the `if (kc + 1 < NC)` predicate and its 4 setup instructions disappear: `const int onext = (kc + 1 < NC) ? (kc + 1) : kc;` computed as `min(kc+1, NC-1)` once per chunk (1 IMNMX) and use `pwp[onext*16]`. Same for the two x pointers (clamped offsets re-fetch the last chunk, harmless).

4) POINTER ARITHMETIC: keep exactly two 64-bit x pointers and one 32-bit weight index; do not keep separate increment instructions for four pointers. Target <= 6 address-update instructions per chunk.

5) STORE BANK CONFLICTS: 1.45M conflicts on shared stores (3.58M store wavefronts for 0.54M stores). Check the two `*(uint4*)&sA[...]` stores and the two `*(uint4*)&sB[...]` stores in the source page: if any of them shows L1 Wavefronts Shared > ideal, change that store's thread->address map so that lanes 0-7, 8-15, 16-23, 24-31 each write one contiguous 128 B run (i.e. the 8 lanes of a phase differ only in the 16 B offset inside one padded row). Do not change the shared row strides (136 / 72 halves) - they are required by the ldmatrix pattern.

6) Do not add warps, do not split k, do not use named barriers, do not change KC, do not touch `prepare_w4a16_weights`, the fallback kernel, the literal kernel name, the numerics (sB = exact integer (q-8) in FP16, tmp[] = one 128-k group in fp32, acc += tmp*scale in fp32, single final __float2half_rn), and never fold the scale into the FP16 weight.

CHECK BEFORE FINISHING: Registers Per Thread should fall from 68 toward ~50, Local Memory Spilling Requests = 0, issued instructions should fall from 10.9M toward ~7.5M, dram__bytes_read.sum still ~23.8 MB, and time should go 71.6 us -> 52-58 us.
