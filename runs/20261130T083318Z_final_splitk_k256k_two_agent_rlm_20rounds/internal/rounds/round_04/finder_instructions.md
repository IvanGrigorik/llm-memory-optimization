
Keep round 3's kernel exactly as it is — tile 128x256, BK=32, THREADS=512, SPLITK=4 (grid 4x8x4), STAGES=3, LDA=40/LDB=264, smem 81408 B, the cp.async helpers, the split-K epilogue through the dead pipeline buffer, and `cudaMemsetAsync` of C in `launch_gemm`. Change only the **inner loop scheduling and address arithmetic**. Same literal name `gemm_kernel`, same `launch_gemm` signature.

## 1. Software-pipeline the fragments inside a stage (main change)
Today all 12 `ldmatrix` of a k-tile are issued back to back and every warp then stalls on them (`short_scoreboard` 12.6 % of warp cycles), so the LSU phase and the tensor phase never overlap. Split the fragment registers so B is **recycled** (costs no registers) and A is **double buffered** (+16 registers only):

```cpp
wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> af[2][2];   // [buf][i]
wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::row_major> bf[4];      // recycled per j
wmma::fragment<wmma::accumulator,16,16,16,float> acc[2][4];                // 64 regs, unchanged

// preload kk = 0
for (int i=0;i<2;++i) wmma::load_matrix_sync(af[0][i], sA + (wm*32+i*16)*LDA + 0, LDA);
for (int j=0;j<4;++j) wmma::load_matrix_sync(bf[j],     sB + 0*LDB + (wn*64+j*16), LDB);
#pragma unroll
for (int kk=0; kk<BK; kk+=16) {
    const int p = (kk>>4)&1;
    const bool more = (kk+16 < BK);                        // compile-time under the unroll
    if (more) for (int i=0;i<2;++i)
        wmma::load_matrix_sync(af[p^1][i], sA + (wm*32+i*16)*LDA + kk+16, LDA);   // A prefetch
    #pragma unroll
    for (int j=0;j<4;++j) {
        #pragma unroll
        for (int i=0;i<2;++i) wmma::mma_sync(acc[i][j], af[p][i], bf[j], acc[i][j]);
        if (more) wmma::load_matrix_sync(bf[j], sB + (kk+16)*LDB + (wn*64+j*16), LDB); // bf[j] is dead here
    }
}
```
Keep the `j`-outer / `i`-inner MMA order — that is what makes `bf[j]` dead after two `mma_sync` and lets its registers be refilled while the tensor pipe works. Do not move the A prefetch after the mma loop.

## 2. Hoist every per-iteration address computation out of the k-loop
About 37 % of the issued instructions in round 3 are address/loop bookkeeping (`cvta`, `stage_A`, `r/q` recomputation, the `cur`/`nxt` rotations: 29.3 M + 21.0 M + 12.6 M + 25.2 M + 25.2 M instructions). Before the loop compute once, per thread:
```cpp
const int ra = tid>>2, qa = (tid&3)<<3;        // A chunk: 1 per thread
const int rb = tid>>5, qb = (tid&31)<<3;       // B chunk: 2 per thread (second one +THREADS chunks)
unsigned aoff = (unsigned)((ra*LDA + qa) * sizeof(__half));
unsigned boff0 = (unsigned)((rb*LDB + qb) * sizeof(__half));
unsigned boff1 = (unsigned)((((rb+16)*LDB) + qb) * sizeof(__half));   // rb+16 for the 2nd half
unsigned sbase = (unsigned)__cvta_generic_to_shared(smem);
const __half* Arow = A + (std::size_t)(bm+ra)*K + qa;
const __half* Brow = B + (std::size_t)rb*N + bn + qb;   // second B chunk: rb+16 row, same qb
```
and three shared bases `sA0/sB0`, `sA1/sB1`, `sA2/sB2` (compile-time offsets from `sbase`). Then a copy is a single `cp.async.cg.shared.global [sbase_reg+imm]` with a precomputed shared address and a global pointer that only advances by `BK` (A) / `BK*N` (B) per tile — no `cvta`, no multiply, no `stage_A` call inside the loop.

## 3. Unroll the k-loop by STAGES so the stage index is compile-time
Make the step body a `template<int CUR>` inline function (`load` target = `(CUR+2)%3`, also compile-time) and write
```cpp
for (int kb = 0; kb < KTILES; kb += 3) {          // KTILES = 2048
    step<0>(); if (kb+1 < KTILES) step<1>(); if (kb+2 < KTILES) step<2>();
}
```
The two guards are uniform across the block and cover the 2048 % 3 = 2 tail. Inside `step`, keep exactly one `cp_wait<STAGES-2>()` + one `__syncthreads()` before the compute and the unconditional `cp_commit()` after the refill; prologue still loads stages 0 and 1 with a commit each. This removes the `cur`/`nxt` select chains and lets the compiler fold the stage pointers into immediate offsets.

## 4. Evidence (round-3 profile, kernel 3.25 ms, harness 5.19 ms)
Tensor pipe is the limit at 69.2 % of peak while the LSU shared-read phase (0.094 B/MAC, 12 `ldmatrix` per warp-stage, each producing 2 wavefronts) cannot overlap it; stalls are `math_pipe_throttle` 11.9, `short_scoreboard` 2.8, `wait` 2.5, `barrier` 1.7 per issue. Issue slots are only 18 % busy but 37 % of the instructions are address bookkeeping, and `smsp__warps_eligible` is 0.37. The ceiling is 1/0.692 = 1.45x, so the whole game is keeping the tensor pipe fed: overlap the ldmatrix stream with the HMMA stream (1) and delete the bookkeeping that delays it (2, 3).

## 5. Pitfalls
- Round 1 failed to compile because a device helper named `wmma::` without `using namespace nvcuda;` in scope — put it inside every templated helper.
- Register budget is hard: 512 threads -> 128 regs/thread. `acc` (64) + `af` (32) + `bf` (32) is the bulk; the hoisted addresses must be scalars, not arrays. If ptxas spills (any `LDL/STL` in the inner loop), drop the `af` double buffer to a single buffer and keep only the `bf` recycling — that alone still removes most of the stall.
- Do not add a second `__syncthreads()`, do not move `cp_wait`/`cp_commit` inside a divergent branch, and keep the epilogue, the `cp_wait<0>()` before it and the memset unchanged.
- Every C element must still be written by exactly 4 blocks; no `blockIdx.z`-dependent shortcuts. No tail handling in K, M or N.
