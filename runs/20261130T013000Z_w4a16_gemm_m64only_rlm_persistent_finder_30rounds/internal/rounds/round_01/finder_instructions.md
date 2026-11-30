
GOAL: replace the baseline (5.47 ms) with a tiled kernel that reads the 22.5 MB of packed weights from DRAM ONCE and reuses every dequantized weight across all 64 rows of x. The baseline reads each weight column 64 times (m row-blocks) with a 2048-byte stride between neighbouring threads: ~1.4 GB of uncoalesced DRAM traffic. Target ~0.1 ms.

FACTS: m=64, n=11008, k=4096, group=128. packed_w is [n][k/8] uint32 (nibble j of word w = weight k=8w+j, low nibble first), packed_s is [n][k/128] half, y is [m][n] row-major. Keep `prepare_w4a16_weights` exactly as it is (plain D2D copy). Keep the main kernel's literal name `w4a16_gemm_kernel` (the profiler selects by that name). Only kernel.cuh may change.

TWO KERNELS per launch_w4a16_gemm call.

(1) `w4a16_prep_x_kernel` — transpose x once per call into a static device buffer `__device__ __half g_xT[4096*64];` (g_xT[kk][r], kk<k, r<64), g_xT[kk][r] = x[r][kk] for r<m and 0 for r>=m. Do it as a padded shared-memory tile transpose (e.g. `__shared__ __half st[64][72]`), coalesced 16-B global reads and coalesced 16-B global writes, one block per 64-k tile, 128–256 threads. It only moves 1 MB, so 2–3 us is fine: correctness first. This transpose is the enabler — the main kernel then reads x with 16-B shared loads instead of 4 scalar loads per k, which halves its shared-memory traffic. Launch it on the same stream, immediately before the main kernel.

(2) `w4a16_gemm_kernel` — grid = (n/32, 1), blockDim = 128, tile = ALL 64 rows x 32 columns, thread tile = 4 rows x 4 columns = 16 fp32 accumulators.
  Mapping: tc = threadIdx.x & 7 -> column c0 = tc*4 (block-local); ty = threadIdx.x >> 3 (0..15) -> row r0 = ty*4; col0 = blockIdx.x*32. Consecutive tc cover consecutive 4-column groups so the y stores coalesce.
  Shared: `__shared__ float sx[64][68];` (k-chunk x row, stride 68 keeps float4 alignment: &sx[kk][r0] with r0%4==0 is 16-B aligned) and `__shared__ float sw[64][36];` (k-chunk x column, stride 36). 26 KB per block, 3 blocks/SM.
  k-chunk KC = 64 -> 64 iterations, k0 = kc*64. KC=64 also makes one column's weight chunk exactly 32 B = one full DRAM sector.

  Load phase for chunk kc:
   x: thread t reads 4 uint4 (i=0..3): e = t + 128*i, kk = e/8, r = (e%8)*8; load `uint4` from g_xT + (k0+kk)*64 + r (8 halves = 8 consecutive rows at one k), convert the 8 halves to float and write two `float4` to &sx[kk][r].
   w: thread t -> col_local = t & 31, q = t >> 5 (0..3). One `uint2` load at packed_w[(col0+col_local)*(k/8) + k0/8 + 2*q] (8 B aligned) gives words for k = k0+16q .. +15; scale = __half2float(packed_s[(col0+col_local)*(k/128) + k0/128]) (one 64-wide chunk always lies inside one 128-group, so one scale per column per chunk). Then for b=0..15: word = (b<8? w0 : w1); nib = (word >> (4*(b&7))) & 15; sw[q*16 + b][col_local] = (float)((int)nib - 8) * scale. Folding the scale here is exact (small integer x fp16 value in fp32) and removes ALL per-FMA dequantization work. This mapping keeps both the global read and the shared store conflict-free (32 columns per warp).
  Compute phase: for kk in 0..63: `float4 xa = *(float4*)&sx[kk][r0]; float4 wa = *(float4*)&sw[kk][c0];` then 16 `fmaf` into acc[4][4]. Do not unroll the kk loop fully; #pragma unroll 8 is fine.
  Epilogue: y[(r0+i)*n + c0 + j] = __float2half_rn(acc[i][j]) — write each row's 4 halves as one 8-B store (uint2/__half2 pair), skip rows >= m.

  SOFTWARE PIPELINE (important: only ~10 warps/SM, the kernel is latency-exposed): prefetch chunk kc+1 into registers at the top of iteration kc, after the shared stores and before the compute loop, so each global load has a full 64-k compute window to land. Loop body: `__syncthreads();` write the prefetched registers into sx/sw; `__syncthreads();` issue the prefetch loads (4 uint4 for x, 1 uint2 + 1 half for w) for chunk kc+1; run the 64-k compute loop. Prologue loads chunk 0; guard the last prefetch. Budget ~60-72 registers: 16 accumulators + 16 prefetch + addressing; put `__launch_bounds__(128)` on the kernel.

NUMERICS: fp32 accumulation over all k, single final __float2half_rn. The folded scale is exact, so this is well inside the tolerance.

GUARD: main kernel assumes m<=64, n%32==0, k%128==0. For any other shape launch a simple fallback (keep the current baseline loop, renamed `w4a16_gemm_fallback_kernel`) so generality is preserved.

DO NOT: keep the old per-column strided weight loop in the timed path, allocate memory per call, add a second __syncthreads-free shortcut that breaks the shared-memory reuse, or use any library.
