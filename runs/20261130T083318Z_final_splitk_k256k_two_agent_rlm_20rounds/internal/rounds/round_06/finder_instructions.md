
Take round 4's kernel (the fastest: tile 128x256, 16 warps / 512 threads, warp tile 32x64, split-K=4, grid 4x8x4, epilogue through the dead pipeline buffer + atomicAdd, `cudaMemsetAsync` of C). Keep the literal name `gemm_kernel`, the `launch_gemm` signature, the warp mapping, the fragment scheduling (`af[2][2]` double buffer, `bf[4]` recycled, j-outer/i-inner mma), the hoisted copy addresses and the epilogue. Change **three coupled things**: BK 32 -> 64, stages 3 -> 2 with the load issued *before* compute, and the A tile stored **chunk-major (unpadded, ldm=16)** so the bigger tile still fits in shared memory.

## 1. Why (round-4 profile, 5.111 ms)
Tensor pipe 70.1 % of peak, i.e. only 1.45x of headroom. Per issued instruction a warp spends `math_pipe_throttle` 13.0 (healthy, pipe busy), **`barrier` 3.32 (13.6 % of warp time)** and **`wait` 2.64 (10.8 %)**, plus `mio_throttle` 2.60. There are 2048 block-wide `__syncthreads()` per block, one per 32-wide k-tile. Halving that count and giving every load a full tile-time of overlap is the biggest remaining lever; register pressure (124) forbids more warps, and 2 blocks/SM is impossible at this tile size.

## 2. New constants
```
BM=128, BN=256, BK=64, THREADS=512, STAGES=2
KSPLIT=65536, KTILES=KSPLIT/BK=1024, grid dim3(4,8,4)
A_STAGE = BM*BK              = 8192 halves    (unpadded, chunk-major)
B_STAGE = BK*(BN+8)          = 16896 halves   (padded, unchanged layout)
SMEM_BYTES = STAGES*(A_STAGE+B_STAGE)*2 = 100352   // <= 101376
```
Drop `LDA`; keep `LDB = BN+8 = 264` for B only.

## 3. A tile in shared: chunk-major, 16-half (32 B) chunks
Element (row, col) of the A k-tile lives at index `((col>>4)*BM + row)*16 + (col&15)` (max index 8191). So a 16-column k-slice is one contiguous run of 128 rows x 16 halves, and rows inside a chunk are contiguous at a 16-half stride. That makes an A fragment a single `ldmatrix` with `ldm = 16`:
```cpp
// a-frag for rows wm*32+i*16 (16 rows), k-columns kk..kk+15
wmma::load_matrix_sync(af[p][i], sA + ((kk>>4)*BM + (wm*32+i*16))*16, 16);
```
(rows r..r+15 sit at base + j*16 halves, exactly what `ldm=16` tells ldmatrix; 32-B aligned; 16 rows x 32 B = 512 B contiguous -> ideal wavefronts.)
B keeps round 4's layout and `ldm = LDB = 264`:
```cpp
wmma::load_matrix_sync(bf[j], sB + kk*LDB + (wn*64+j*16), LDB);
```

## 4. Copies (still 16 B, fully coalesced, one scalar-address path)
A: 1024 units of 8 halves -> **2 per thread**; B: 2048 units -> **4 per thread**.
```cpp
// A: unit u = tid + i*512, row = u>>3, col = (u&7)<<3
int u = tid + i*512, ar = u>>3, ac = (u&7)<<3;
cp16o<AOFF_STAGE>(a_sh + ((ac>>4)*BM + ar)*16 + (ac&15), Ap + ac);   // Ap = A + (bm+ar)*K + kbase + kt*BK
// B: unit v = tid + i*512, row = v>>5, col = (v&31)<<3
int v = tid + i*512, br = v>>5, bc = (v&31)<<3;
cp16o<BOFF_STAGE>(b_sh + br*LDB + bc, Bp + bc);                      // Bp = B + (kbase + kt*BK + br)*N + bn
```
`AOFF_STAGE`/`BOFF_STAGE` are the compile-time stage bases (2 stages), and `Ap`/`Bp` advance by `BK` / `BK*N` per tile. Keep the `+kbase` on the B row pointer (dropping it broke round 4's first two submissions).

## 5. Loop: 2 stages, load before compute
```
// prologue: load_stage(0, tile 0); cp_commit();
for (int kt = 0; kt < KTILES; ++kt) {
    cp_wait<0>();          // tile kt's copies (this warp's) are done
    __syncthreads();       // all warps' copies visible; also all warps finished tile kt-1
    if (kt + 1 < KTILES) load_stage(nxt, kt + 1);   // stage nxt == stage (kt-1)%2: free now
    cp_commit();                                    // always
    compute_stage(cur);                             // 4 kk steps of 16
    cur ^= 1; nxt ^= 1;
}
```
With 2 stages the refill target is the stage the previous tile used, and the barrier at the top of the iteration guarantees every warp is done with it, so the load can be issued **before** compute and overlaps the whole tile (this replaces the extra stage). `cp_wait`, `cp_commit`, `__syncthreads()` stay outside divergent code; the `kt+1 < KTILES` guard is uniform.

## 6. Keep unchanged
Warp mapping `wm=warp>>2, wn=warp&3`, warp tile 32x64, fragment scheduling from round 4, `kbase=blockIdx.z*KSPLIT`, epilogue (two 128-column halves of `Csh[128][128]` floats in the dead buffer, `atomicAdd`, `e+=512`), `cudaMemsetAsync(C,0,M*N*4,stream)` in the launcher, `cudaFuncSetAttribute(..., MaxDynamicSharedMemorySize, 100352)`.

## 7. Pitfalls
- The A chunk-major index is the one thing that must be exact: `((col>>4)*BM + row)*16 + (col&15)`, for **both** the cp.async destination and the fragment base. Verify a few: (row 0, col 0) -> 0; (row 1, col 0) -> 16; (row 0, col 16) -> 2048; (row 127, col 48) -> 8176.
- Do not pad A and do not use `ldm=BM*BK`; A's stride is 16 halves.
- 100352 B is 3 KB below the 101376 B opt-in limit; if it does not fit, keep the A layout change and drop to `BN=256, BK=64, STAGES=2` unchanged elsewhere (do not shrink the tile).
- Registers: keep <= 128/thread at 512 threads (`__launch_bounds__(512)`), no spills. If ptxas needs room, drop the `af` double buffer to a single buffer (keep `bf` recycling).
- Every C element must be written by exactly 4 blocks; never skip the memset. No tail handling: 1024/128=8, 1024/256=4, KTILES=1024 exact.
- Put `using namespace nvcuda;` inside every device helper that names `wmma` (round 1 failed to compile on this).
