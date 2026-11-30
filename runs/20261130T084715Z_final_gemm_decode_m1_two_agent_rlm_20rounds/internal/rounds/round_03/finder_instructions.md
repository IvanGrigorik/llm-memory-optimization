BASE: round 2 (0.5435 ms). Its load path is now perfect - l1tex load sectors 14.79 M vs the 14.68 M ideal (0.8 % excess, was 4.06x in round 1) and dram__bytes_read = 469.8 MB = K*N*2, i.e. B is read exactly once. But gemm_kernel alone is 539.6 us at 870.7 GB/s = 95.6 % of the sustained DRAM peak, and the remaining ~4 us is round 2's own overhead: it writes 3.67 MB of split-K partials to DRAM (KSPL=32 rows of N floats), re-reads them in reduce_kernel, and pays a second launch. Round 1 (0.5418 ms) had NO partial traffic at all (in-block reduction) but 4x the L1 sectors. This round merges round 2's int4 load path with round 1's zero-partial epilogue, and adds an evict-first streaming hint for B.

GOAL: keep B read exactly once with ideal sectors, remove the 7.3 MB partial round-trip and the second kernel, and stay at >=95 % of DRAM peak. Target ~0.535 ms.

NEW DECOMPOSITION (exact for this shape; cross-block split-K disappears, so every C element is produced by gemm_kernel alone - no scratch buffer, no second launch, no static state):
- BN = 128 columns per block, NB = N/BN = 224 blocks (grid = 224, 1-D), THREADS = 256.
- Split K *inside* the block, exactly as round 1 did: COLTH = 128/8 = 16 column slots, KGRP = 256/16 = 16 k groups.
  `const int s = threadIdx.x % 16;`   // column slot, owns columns n0 + s*8 .. +8
  `const int g = threadIdx.x / 16;`   // k group, owns k rows g, g+16, g+32, ...
  `const int n0 = blockIdx.x * 128;`
- Per thread: 512 k rows x 16 B = 8 KB; block streams 128 cols x 8192 rows x 2 B = 2 MB; 224 blocks x 2 MB = 448 MB = B exactly once. 224 blocks are all resident (1.58 blocks/SM, 256 threads -> <= 6 blocks/SM), so DRAM stays saturated from t=0 to the end.
- Shared: keep round 1's `__shared__ __align__(16) __half sA[K]` (16 KB) holding the whole A row, staged once per block with `int4` copies (2 passes of 256 threads x 8 halves = 4096 halves = K) and one `__syncthreads()`. sA[k] is the same address for every lane of a warp -> broadcast, conflict free.
- Main loop, keep round 2's int4 load style and UNROLL = 8:
  `const std::size_t KSTEP = (std::size_t)KGRP * N;`  // 16 k rows apart
  `const __half* bp = B + (std::size_t)g * N + (n0 + s * 8);`
  `for (int i = 0; i < K / KGRP; i += UNROLL) { int4 v[8]; #pragma unroll for (u=0;u<8;++u) v[u] = __ldcs(reinterpret_cast<const int4*>(bp + (std::size_t)u * KSTEP)); #pragma unroll for (u=0;u<8;++u) accum8(acc, __half2float(sA[g + KGRP*(i+u)]), v[u]); bp += (std::size_t)UNROLL * KSTEP; }`
  Loop count is 512/8 = 64 iterations, exact. `accum8(Acc8&, float a, const int4& r)` keeps round 2's body: unpack r as four `__half2` via `*reinterpret_cast<const __half2*>(&r.x)` etc., `__half22float2`, 8 `fmaf` into 8 FP32 accumulators.
  `__ldcs` is the streaming (evict-first) load: B has zero reuse, so it should stop 448 MB of streaming data from thrashing the 100 MB L2 that the C stores and the A row want. It must still compile to a single 128-bit `LDG.E.128...CS` per load - check the SASS line for `v[u]` and keep the 16 B vector width. If `__ldcs` does not compile for `int4` on this toolchain, use plain `*reinterpret_cast<const int4*>(...)` (as in round 2) and say so in your summary; do not fall back to a struct of `__half2`.
- Epilogue, zero DRAM traffic (round 1's scheme, sized for 16 groups x 128 columns = 8192 B):
  `__syncthreads();`  // sA is dead after the k loop
  `float* red = reinterpret_cast<float*>(sA);`  // 16 x 128 floats = 8 KB, fits in the 16 KB sA
  `float* mine = red + g * BN + s * 8;` write acc.a0..a7.
  `__syncthreads();`
  `if (threadIdx.x < 128) { float sum = 0.f; #pragma unroll for (int q = 0; q < 16; ++q) sum += red[q*BN + threadIdx.x]; C[n0 + threadIdx.x] = sum; }`
  Every C element is written exactly once, deterministically, in FP32.

WHAT TO KEEP FROM ROUND 2: the `int4` (not `__align__(16)` struct of `__half2`) global load type, 16 B per thread per k row, `__restrict__` pointers, the FP32 `fmaf` accumulation (compute is ~2 % of the time), the A-row shared staging with one `__syncthreads()`, and the exact interface: kernel literally named `gemm_kernel`, `launch_gemm(const __half* A, const __half* B, float* C, cudaStream_t stream)` launching `gemm_kernel<<<224, 256, 0, stream>>>(A, B, C)`.

WHAT TO DELETE FROM ROUND 2: the `static float* gP` cudaMalloc'd split-K buffer, the partial stores, and `reduce_kernel` (and its launch). Do not keep any static or `__device__` state at all.

PITFALLS:
- Round 1's first submission failed all 28672 outputs because the reduction used a file-scope `__device__` scratch; round 2 passed with a `static`+cudaMalloc buffer. This round needs neither - the whole reduction is in shared memory inside gemm_kernel.
- Do not use `KSPL*N`-style strides from round 1: here the k stride is `KGRP*N = 16*N`.
- Do not forget the `__syncthreads()` before reusing sA as the reduce buffer, and do not let more than one warp write the same `red` slot.
- Everything divides exactly (28672 = 224*128, 8192 = 16*512, 512/8 = 64, 128 = 16*8): no tails, no masks, no ROW_TAIL.
- If ptxas reports more than 128 registers per thread, drop UNROLL to 4 (the block must stay at <= 6 blocks/SM, i.e. <= 128 regs for 256 threads); never split the 8 accumulators into two passes over B, that would double DRAM reads.