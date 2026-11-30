STATUS: round 3 (0.5316 ms) is essentially at the hardware limit, and it must stay the base. Its gemm_kernel is 535.8 us at dram__bytes_read = 469.8 MB, dram__bytes_read.pct_of_peak_sustained_elapsed = 96.24 %, dram__cycles_active = 96.78 % of elapsed, 8 x LDG.E.EF.128 per loop iteration (ideal 14.79 M L1 sectors, 0.8 % excess), 56 registers, L1 7.8 %, L2 28 %, FMA pipe ~2 %, issue slots idle. There is no structural problem left, so this round is a deliberate small experiment on the only two remaining inefficiencies I can measure; if either one regresses, revert that one change and keep round 3's numbers.

The two remaining losses:
1. Tail/serialisation loss from low parallelism. Achieved occupancy is only 26.7 % (12.8 warps/SM) because there are just 224 blocks of 256 threads = 1.58 blocks/SM and launch__occupancy_limit_registers = 4 blocks. DRAM is idle for the A-staging prologue, for the epilogue barriers, and for the whole time the last blocks on the last SMs run their tail with little work left. Also dram__bytes_read is 96.2 % but dram__cycles_active is 96.8 %: ~3 % of DRAM time is still idle, and the WorkloadImbalance rule reports SM active cycles from -30 % to +15 % of the mean.
2. The first B loads only start after the A staging + `__syncthreads()`, so the DRAM queue is empty for the first ~1-2 us of every block.

CHANGE 1 (parallelism): raise the block to 512 threads so 2 blocks fit per SM and there are 32 warps/SM instead of 12.8.
- THREADS = 512, NSLOT = 16 (BN/VEC = 128/8, unchanged), KGRP = THREADS/NSLOT = 32, KC = K/KGRP = 256 k rows per thread, UNROLL = 8, so 256/8 = 32 exact iterations.
- `const int s = threadIdx.x % NSLOT;` and `const int g = threadIdx.x / NSLOT;` (g in 0..31), k stride unchanged: `KSTEP = (std::size_t)KGRP * N` (now 32*N), and `bp = B + (std::size_t)g * N + (n0 + s * VEC)`.
- `__launch_bounds__(512, 2)` and keep registers <= 64 (512 x 64 x 2 = 65536 = exactly the register file, 2 blocks/SM). Round 3 used 56 registers with 8 int4 in flight, so 64 should hold; if ptxas reports any spill (local memory) or > 64 registers, drop UNROLL to 6 or 4 rather than losing the second block per SM.
- Epilogue: KGRP is now 32, so the reduce buffer is 32 x 128 floats = 16 KB, exactly sA's size. Keep the same code with KGRP substituted (`red[q * BN + threadIdx.x]` for q = 0..31, written as `*reinterpret_cast<float4*>(red + g * BN + s * VEC)`); `if (threadIdx.x < BN)` still writes 128 coalesced floats. The existing `static_assert(KGRP * BN * sizeof(float) <= K * sizeof(__half))` must still pass (32*128*4 = 16384 = 8192*2). If you prefer more headroom, keep the FP32 partials for 32 groups in the same 16 KB.

CHANGE 2 (prologue overlap): issue the first UNROLL B loads before staging A, so DRAM is busy during the A copy and the barrier:
```
  int4 v0[UNROLL];
  #pragma unroll
  for (int u = 0; u < UNROLL; ++u) v0[u] = __ldcs(reinterpret_cast<const int4*>(bp + (std::size_t)u * KSTEP));
  // ... existing A staging (APASS = K/(THREADS*VEC) = 2 passes of 512 threads) ...
  __syncthreads();
  #pragma unroll
  for (int u = 0; u < UNROLL; ++u) accum8(acc, __half2float(sA[g + KGRP * u]), v0[u]);
  bp += (std::size_t)UNROLL * KSTEP; ai = g + KGRP * UNROLL;
  for (int i = UNROLL; i < KC; i += UNROLL) { ...unchanged round-3 body... }
```
  The A staging must still cover all K halves: APASS = K/(512*8) = 2 passes.

KEEP EXACTLY AS IN ROUND 3: `__ldcs` on every B load (it must stay a single 128-bit LDG.E.EF.128 per 16 B - check the SASS line for the load and do not let it become 2 x 64-bit or 4 x 32-bit), the `int4` type for A staging and B loads (never a struct of `__half2`), the `accum8(Acc8&, float, const int4&)` body with `__half22float2` + 8 `fmaf` in FP32, the single shared `sA[K]` (16 KB) staged once per block, the in-block split-K epilogue with its two `__syncthreads()`, the grid of `N/BN = 224` blocks, `__restrict__` pointers, the literal kernel name `gemm_kernel`, and `launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream)` launching `gemm_kernel<<<224, THREADS, 0, stream>>>(A, B, C)`. No static or `__device__` state, no second kernel, no partials in DRAM.

PITFALLS:
- Do not change BN (128) or the grid (224): B must keep being read exactly once with 16 B per thread per k row.
- Do not add `__syncthreads()` inside the k loop, and do not let the number of in-flight loads fall below 4.
- Everything must still divide exactly (28672 = 224*128, 8192 = 32*256, 256/8 = 32, 128 = 16*8, 512*8*2 = 8192): no tails, no masks.
- This is a small expected gain (the DRAM bus is already 96 % busy). Report the measured dram__bytes_read.pct_of_peak_sustained_elapsed and the register count in your summary so the next round can tell whether parallelism or bus idle is the real remaining loss.