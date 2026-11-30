
Round 4 is correct at 0.0829 ms (71.7 us GPU). IMPORTANT DIAGNOSIS - do not chase occupancy limits: the grid is only 344 blocks (n/32), so the machine has just 344/142 = 2.42 blocks per SM to run. Achieved occupancy is 18.0 warps/SM, which is exactly the hard cap 2.42 blocks x 8 warps. Register and shared-memory limits are irrelevant: raising them cannot add a single warp. And with 8 warps per block and 2 n-tiles per warp, the total warp count is fixed at (m/16) x (n/8) / nt = 4 x 1376 / 2 = 2752 warps, i.e. 19.4 warps/SM, no matter how you tile the columns.

The stall profile agrees: 75.1% of scheduler cycles have no eligible warp; stalls are mio_throttle 33%, barrier 16%, long_scoreboard 13%, math_pipe 8.7%, wait 8.4%, short_scoreboard 6.8%. Tensor pipe 28.6% busy, instructions 15.7M, shared wavefronts 8.18M (~5.8 per mma). The kernel is starved of parallelism, not of bandwidth (DRAM 36%) or shared throughput.

THE FIX: split k inside the block. One block keeps the 64 rows x 32 columns tile but is 512 threads = 16 warps = two independent halves; half h handles k in [h*2048, (h+1)*2048). That doubles the warps in flight to 5504 (38.8/SM, 32 resident) with ZERO extra DRAM traffic (each weight is still read exactly once) and no extra kernel launch. The two halves are combined once at the end in shared memory.

Keep everything else from round 4 exactly: 2 n-tiles per warp, the two ldmatrix.x4 (A and B) per k16 step, the zero-operand first mma of each group (no tmp zeroing), the byte_perm dequant, and the numerics (sB = exact integer (q-8) in FP16, tmp[] = one 128-k group in fp32, acc += tmp*scale in fp32, one final __float2half_rn). Never fold the scale into the FP16 weight.

IMPLEMENTATION
- Launch: `w4a16_gemm_kernel<<<n/32, 512, 0, stream>>>` with `__launch_bounds__(512, 2)`. Registers must stay <= 64 (2 blocks x 512 threads = 1024 threads/SM); the budget is acc[2][4] + tmp[2][4] + 4 A regs + 4 B regs + 1 weight prefetch + addressing, so ~45. If it spills, drop the weight register prefetch before dropping to (512,1).
- Shared (~37.3 KB, under the 49 KB static limit, so 2 blocks fit in 100 KB):
    __shared__ __align__(16) __half sA[2][64][72];   // [half][row][kk]
    __shared__ __align__(16) __half sB[2][32][72];   // [half][col][kk]
    __shared__ __half ss[32][33];                    // per-column scales, loaded once
    __shared__ float red[64][33];                    // half 1's partial sums
- Mapping inside a half: hp = wrp >> 3 (0 or 1), w = wrp & 7 -> arow = 16*(w & 3), nbase = 16*(w >> 2), nt = 0,1 (columns nbase + 8*nt + gid), lane -> gid = lane>>2, tig = lane&3. Identical to round 4 but with k0 = hp*2048 + kc*KC and 32 chunks per half.
- KC = 64 (back to half a scale group; the group flush happens when (kc & 1), with the group index g = hp*16 + (kc >> 1)). Per half and chunk, with its own 256 threads (threads 0-255 = half 0, 256-511 = half 1; tl = threadIdx.x & 255): x = 2 uint4/thread (e = tl + 256*i, row = e>>3, part = e & 7, from x + row*k + k0 + part*8 into &sA[hp][row][part*8]); weights = exactly 1 uint32/thread (col = tl & 31, q = tl >> 5, word = packed_w[(col0+col)*kwords + (k0>>3) + q], one uint4 store to &sB[hp][col][8*q]).
- Use `cp.async.cg.shared.global [dst], [src], 16, %sz;` for the x tile instead of LDG+STS: it needs no registers, which is what keeps us at 64, and it removes 2 instructions per thread per chunk. Pass sz = 16 for row < m and sz = 0 (zero fill) for row >= m. Then `cp.async.commit_group; cp.async.wait_group 0;` before the barrier. Keep the weights on the manual path (they need the dequant) with a 1-chunk-ahead register prefetch.
- BARRIERS: the two halves are independent, so do not use __syncthreads() in the k loop. Use named barriers so a half waits only for its own 8 warps:
    asm volatile("bar.sync %0, %1;" :: "r"(hp + 1), "r"(256));
  (barrier 1 for half 0, 2 for half 1; the final combine uses barrier 0 via __syncthreads()). This is what removes the 16% barrier stall: currently all 8 warps idle while the slowest stages.
- COMBINE (once, after the k loop): half 1 writes its 2 x 4 accumulators (scale already applied) to red[row][col] as fp32, then __syncthreads(), then half 0's warps read red and add before the single __float2half_rn and the existing 4-B stores. Half 1 does not store y. Rows >= m: skip.
- Keep the generic fallback path and prepare_w4a16_weights untouched.

WHY IT SHOULD WIN: same instruction stream per warp but 32 warps/SM instead of 18, so the mio/barrier/long_scoreboard stalls overlap instead of serialising; DRAM stays at 23.8 MB. Expect 71.7 us -> 40-50 us. Checks before finishing: Local Memory Spilling Requests = 0, Registers Per Thread <= 64, achieved occupancy >= 28 warps/SM, dram__bytes_read.sum still ~23.8 MB.
