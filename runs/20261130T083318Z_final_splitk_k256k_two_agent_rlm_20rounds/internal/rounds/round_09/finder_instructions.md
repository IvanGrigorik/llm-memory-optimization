
Build on round 7 (the fastest, 2.961 ms). Keep its structure byte-for-byte: tile 128x256, BK=64, STAGES=2 with load-before-compute, chunk-major A (ldm=16), padded B (LDB=264), split-K=4 grid (4,8,4), one `cp_wait<0>` + one `__syncthreads()` per k-tile, unconditional `cp_commit()`, hoisted copy addressing, the shared-memory split-K epilogue with `atomicAdd`, the launcher memset, `cudaFuncSetAttribute(..., 100352)`. Change **the block shape to 256 threads / 8 warps with a 64x64 warp tile**. Same literal name `gemm_kernel`, same `launch_gemm` signature. Do **not** touch the copy unit mappings (round 8 changed them and lost 2x).

## 1. Why (round-7 profile: 3.10 ms kernel, 195.7 k warp-stall samples)
- **18.7 % of all warp samples are `long_scoreboard` on lines whose only job is to reload a spilled address**: `ld_b` 13.5 k, `ld_a` 6.5 k, B copy lines 5.7 k + 4.7 k + 3.1 k + 3.1 k. ptxas is pinned at its 128-register ceiling (512 threads) and spills the copy/fragment base pointers (12.6 MB local traffic, 29.4 M local sectors).
- With 256 threads ptxas may use up to **255 registers per thread** and one block per SM already uses the whole 100 KB of shared memory, so the occupancy cost of bigger per-thread state is exactly zero. A 64x64 warp tile needs ~160 fragment registers + ~20 for addresses: no spills, and it also cuts work per MAC.

## 2. New thread mapping
```
THREADS = 256, __launch_bounds__(256)      // 8 warps, 1 block/SM (smem unchanged 100352 B)
warp = tid >> 5                            // 0..7
wm   = warp >> 2                           // 0..1 -> rows wm*64 .. wm*64+63
wn   = warp & 3                            // 0..3 -> cols wn*64 .. wn*64+63
```
Fragments: `a[4]`, `bf[4]`, `acc[4][4]` (a-frag 4 regs, b-frag 4 regs, acc 8 regs -> 16 + 16 + 128 = 160).

## 3. Compute: 8 ldmatrix per 16 mma (was 6 per 8)
```cpp
// preload B for kk = 0
for (int j = 0; j < 4; ++j) wmma::load_matrix_sync(bf[j], sb + (wn*64 + j*16), LDB);
#pragma unroll
for (int kk = 0; kk < BK; kk += 16) {                       // 4 steps, kk is an immediate
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        wmma::load_matrix_sync(a[i], sa + ((kk>>4)*BM + (wm*64 + i*16))*16, 16);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            wmma::mma_sync(acc[i][j], a[i], bf[j], acc[i][j]);
            if (i == 3 && kk + 16 < BK)                     // bf[j] dead after the last i
                wmma::load_matrix_sync(bf[j], sb + (kk+16)*LDB + (wn*64 + j*16), LDB);
        }
}
```
The `if (i == 3 ...)` recycle keeps `bf` at 4 fragments and spreads the next step's 4 B loads over the last row of mma. Every address is `base + immediate` off the two bases `sa`, `sb`; do not create per-step pointer variables or arrays.

## 4. Copies: 256 threads, same unit mappings, more units per thread
Keep round 7's mapping rules exactly (global coalescing must not change), only with `THREADS = 256`:
- A: 1024 units of 8 halves -> **4 per thread**, `u = tid + i*256`, `ar = u>>3`, `ac = (u&7)<<3`; destination `a_sh + ((ac>>4)*BM + ar)*16 + (ac&15)`; unit `i` is `+256` units = +32 rows -> shared `+32*16` halves, global `+32*K` halves, both compile-time immediates.
- B: 2048 units -> **8 per thread**, `v = tid + i*256`, `rb = v>>5`, `qb = (v&31)<<3`; destination `b_sh + rb*LDB + qb`; unit `i` is `+8` rows -> shared `+8*LDB` halves, global `+8*N` halves, immediates.
Keep `+kbase` on the B row pointer and `+kbase` on the A row pointer (round 4's first two submissions were rejected for dropping it). Six live copy registers at most: one shared base, one global pointer per operand.

## 5. Epilogue (same staging buffer, new warp map)
`cp_wait<0>(); __syncthreads();` then two column halves of `Csh[128][128]` floats in the dead pipeline buffer:
```cpp
for (int h = 0; h < 2; ++h) {
    const int c0 = wn*64 - h*128;              // warp's column base inside this half (may be negative)
    if (c0 >= 0 && c0 < 128)                   // warp-uniform: wn<2 -> half 0, wn>=2 -> half 1
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                wmma::store_matrix_sync(&Csh[wm*64 + i*16][c0 + j*16], acc[i][j], 128, wmma::mem_row_major);
    __syncthreads();
    for (int e = tid; e < BM*128; e += THREADS) {   // 64 elements per thread
        const int r = e >> 7, c = e & 127;
        atomicAdd(&C[static_cast<std::size_t>(bm + r)*N + bn + h*128 + c], Csh[r][c]);
    }
    __syncthreads();
}
```
Keep the `cudaMemsetAsync(C,0,M*N*4,stream)` in `launch_gemm`.

## 6. Acceptance checks before submitting
- Build: registers/thread **<= 200** and **zero** local-memory spill bytes (round 7 has 128 regs + 12.6 MB of spills; this change exists to remove them).
- If ptxas reports spills, reduce the fragment set instead of shipping: recycle `bf` as `bf[2]` with two 32-column passes inside the same kk step (still 8 ldmatrix per kk step, acc unchanged), and report which variant you shipped.
- Correctness: grid stays `dim3(4,8,4)` = 4 k-splits x 4x8 tiles = 128 blocks; every C element is written by exactly 4 blocks.

## 7. Expected effect
Spill traffic and its 18.7 % of `long_scoreboard` disappear, ldmatrix per mma drops 0.75 -> 0.50 and shared-read bytes per MAC 0.047 -> 0.031, so `mio_throttle` (5.03) and `short_scoreboard` (3.51) fall too. The single warp now holds 16 independent HMMA per kk step, which is enough ILP to keep the tensor pipe fed with 2 warps per scheduler. Target ~2.4 ms.

## 8. Pitfalls
- Do not change the copy unit mappings, LDB=264, the A chunk-major index, the tile size, BK, STAGES or the split-K factor.
- `using namespace nvcuda;` must be inside every device helper that names `wmma` (round 1 failed to compile on this).
- Never put `cp_wait`/`cp_commit`/`__syncthreads()` in divergent code; the `kt+1 < KTILES` guard is uniform.
- `wmma::store_matrix_sync` takes `ldm = 128` here (staging row length), not N.
- No tails anywhere; do not read or write A/B; never skip the memset.
