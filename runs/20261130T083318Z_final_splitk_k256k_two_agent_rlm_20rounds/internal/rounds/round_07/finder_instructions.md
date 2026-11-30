
Keep round 6 exactly as it is structurally — tile 128x256, BK=64, STAGES=2 with load-before-compute, chunk-major A (ldm=16), B padded (LDB=264), 512 threads, warp tile 32x64, split-K=4 grid (4,8,4), epilogue in the dead buffer + atomicAdd, launcher memset, `__launch_bounds__(512)`. Change **only the fragment schedule so that the kernel stops spilling registers**. Same literal name `gemm_kernel`, same `launch_gemm` signature.

## 1. The problem (round-6 profile, kernel 3.12 ms)
- 128 registers/thread **and 12.6 MB of local-memory traffic**: `stall:long_scoreboard` = 8.31 per issued instruction, and the samples land exactly on the copy and fragment lines: `cp16o<BASE>(p.a_sh, p.Ap)` 24.1 k samples, `ld_b` 16.2 k (of which long_sb 12.2 k), `ld_a` 13.1 k (long_sb 8.5 k), the three B `cp16o` lines 15.5 k. The spilled values are the hoisted global pointers and shared addresses: every `cp.async`/`ldmatrix` first reloads its address from local memory.
- `stall:short_scoreboard` 3.47 (ldmatrix -> mma dependency) and `math_pipe_throttle` 19.2. Tensor pipe only 61 % of peak, issue slots 8.25 %, `warps_eligible` 0.18.
- Round 4 hit 124 registers with **zero** spills; round 6 spends 128 plus spills because the `af[2][2]` A double buffer and the cross-k step prefetch scheme need extra live registers.

## 2. New fragment schedule (register-neutral, 112 fragment registers)
Drop the A double buffer entirely: `a[2]` single-buffered (16 regs), `bf[4]` recycled (32 regs), `acc[2][4]` (64 regs). Preload `bf` for `kk = 0` before the kk loop, then:
```cpp
#pragma unroll
for (int kk = 0; kk < BK; kk += 16) {            // 4 steps, BK=64
    wmma::load_matrix_sync(a[0], sA + ((kk>>4)*BM + (wm*32 +  0))*16, 16);
    wmma::load_matrix_sync(a[1], sA + ((kk>>4)*BM + (wm*32 + 16))*16, 16);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        wmma::mma_sync(acc[0][j], a[0], bf[j], acc[0][j]);
        wmma::mma_sync(acc[1][j], a[1], bf[j], acc[1][j]);
        if (kk + 16 < BK)   // compile-time true for kk = 0,16,32
            wmma::load_matrix_sync(bf[j], sB + (kk+16)*LDB + (wn*64 + j*16), LDB);  // bf[j] dead here
    }
}
```
Two properties matter and both must be kept:
- `bf[j]` is refilled **immediately after its last use** (a WAR reuse, no extra register), which spreads the 4 ldmatrix of the next k step across the 8 mma of the current one instead of bursting them.
- `a[]` is loaded once per kk step at the top (2 ldmatrix, only 8 regs each), never double buffered.
`ldm` is 16 for A and `LDB = 264` for B, exactly as in round 6.

## 3. Keep the copy addressing in as few registers as possible
Before the k loop keep exactly: one shared base (`sbase`), two global pointers `Ap`/`Bp`, and fold everything else into compile-time immediates (round 6 already did this — keep it). The A destination for unit `i` is `((ac>>4)*BM + ar)*16 + (ac&15)` with `ac = ((tid + i*512) & 7) << 3`, `ar = (tid + i*512) >> 3`; the B destination is `br*LDB + bc` with `br = (tid + i*512) >> 5`, `bc = ((tid + i*512) & 31) << 3`. Recompute the `i = 1` unit from the `i = 0` one with constant offsets only (+1024 halves shared / +64*K global for A, +4224 halves shared / +16*N global for B), as in round 6.

## 4. Verify the budget
Target: **<= 120 registers per thread and zero spill bytes**. Budget: `acc` 64 + `bf` 32 + `a` 16 = 112, plus ~8 for the two pointers, the shared base, the loop counter and the stage immediates. If the build still reports spills or `Local Memory Spilling Requests > 0` in the profile, do this instead of shipping a spilling kernel: use `bf[2]` (16 regs) with **two column passes** per kk step — pass 0 covers columns `wn*64 + 0, +16`, pass 1 covers `wn*64 + 32, +48`, `a[]` is reused across both passes, so the ldmatrix count stays 6 per kk step while the fragment registers drop to 96.

## 5. Everything else stays byte-for-byte
`cp_wait<0>()` then one `__syncthreads()`, then the refill of the other stage, then unconditional `cp_commit()`, then `compute_stage`; 1024 k-tiles per block; `kbase = blockIdx.z*65536`; the `+kbase` on the B row pointer (dropping it broke round 4's first submissions); the two 128-column epilogue halves of `Csh[128][128]` floats with `atomicAdd` and `e += 512`; `cudaMemsetAsync(C,0,M*N*4,stream)`; `cudaFuncSetAttribute(..., 100352)`.

## 6. Expected gain
Removing 14 % of warp time in `long_scoreboard` and halving `short_scoreboard` takes the tensor pipe from 61 % towards ~75 %, i.e. roughly 3.12 -> 2.5 ms of kernel time. The instruction count per warp-tile also drops back to the round-4 level (round 6 issued 302 M instructions for 2x the MACs per tile, round 4 needed 543 M for the same total MACs, so the k-tile count is not the problem — the spill reloads are).

## 7. Pitfalls
- Do not reintroduce `af[2][2]`, `step<CUR>()` prefetching or any other double buffering; that is what caused the spills.
- `using namespace nvcuda;` must be inside every device helper that names `wmma` (round 1 failed to compile on this).
- Keep `cp_wait`, `cp_commit` and `__syncthreads()` out of divergent branches; the `kt+1 < KTILES` guard is uniform.
- No tail handling (1024/128=8, 1024/256=4, KTILES=1024). Every C element written by exactly 4 blocks; never skip the memset.
