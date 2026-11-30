
Build on **round 7** (2.961 ms, the fastest). Round 7 is within a few percent of the card's FP16 tensor peak, and every attempt since (rounds 8-13) traded stalls for instructions without gaining. The one mechanism never tried is **two resident blocks per SM**: today one block owns all 100 KB of shared memory, so during every `cp_wait` + `__syncthreads` + copy phase the tensor pipe of that SM issues nothing (tensor pipe 61 % of peak while `math_pipe_throttle` is 19.2 per issued instruction — the pipe is starved, not idle for lack of work). This round halves the block so two of them overlap, and changes nothing else about round 7's proven inner machinery.

## 1. New configuration (only these constants change)
```
BM = 128, BN = 128, BK = 32
THREADS = 256                     // 8 warps; wm = warp>>1 (0..3) rows wm*32, wn = warp&1 (0..1) cols wn*64
STAGES = 2                        // load-before-compute, exactly round 7's order
SPLITK = 2, KSPLIT = 131072, KTILES = KSPLIT/BK = 4096
LDB = BN + 8 = 136                // B stays padded, unchanged layout
A_STAGE = BM*BK = 4096 halves     // chunk-major, unpadded, ldm = 16 (unchanged formula)
B_STAGE = BK*LDB = 4352 halves
SMEM_BYTES = STAGES*(A_STAGE+B_STAGE)*2 = 33792      // 2*(33792+1024) = 69632 <= 102400 -> 2 blocks/SM
grid = dim3(N/BN, M/BM, SPLITK) = (8, 8, 2) = 128 blocks
```
Keep `__launch_bounds__(256)`, `cudaFuncSetAttribute(..., MaxDynamicSharedMemorySize, 33792)`, `kbase = blockIdx.z*KSPLIT`, `cudaMemsetAsync(C,0,M*N*4,stream)` in the launcher.

## 2. Keep from round 7, byte-for-byte
`struct Pipe` with its by-reference helpers, `cp16o` with compile-time stage immediates, `cp_wait<0>` then `__syncthreads()` then `if (do_load) load_tile<(CUR+1)%STAGES>(p)` then `cp_commit()` then `compute_stage<CUR>`, `Ap`/`Bp` advanced by `BK`/`BK*N` inside `load_tile`, `+kbase` on both pointers, the fragment schedule (`a[2]` single buffered, `bf[4]` recycled right after its last use, `acc[2][4]`, 6 ldmatrix + 8 mma per kk step, all addresses `base + immediate`), and the A chunk-major index `((col>>4)*BM + row)*16 + (col&15)` with `ldm = 16`. **Do not** restructure the state passing (rounds 10, 11, 13 all lost there) and do not remap the copy units (round 12 lost there).

## 3. Copies per stage: 2 A + 2 B units per thread
```
// A: 512 units of 8 halves, 2 per thread.  u = tid + i*THREADS  (THREADS=256)
ar = u >> 2, ac = (u & 3) << 3;         // 4 units per row of 32 halves
dst = a_sh + ((ac>>4)*BM + ar)*16 + (ac&15);   src = A + (size_t)(bm+ar)*K + k0 + ac
// unit i=1 is +256 units = +64 rows: shared +64*16 halves, global +64*K  (immediates)
// B: 512 units of 8 halves, 2 per thread.  v = tid + i*THREADS
rb = v >> 4, qb = (v & 15) << 3;        // 16 units per row of 128 halves
dst = b_sh + rb*LDB + qb;              src = B + (size_t)(k0+rb)*N + bn + qb
// unit i=1 is +256 units = +16 rows: shared +16*LDB halves, global +16*N  (immediates)
```
A warp then reads 8 rows x 64 B of A (each row 64-B aligned, full sectors) and 2 rows x 256 B of B — both fully coalesced.

## 4. Epilogue: two 64-column halves (the full 128x128 float tile no longer fits)
The staging buffer is now 33792 B, so `Csh` is `float[128][64]` = 32768 B with stride 64 floats (256 B, aligned). With `wn = warp&1`, warp `wn` owns exactly columns `wn*64 .. wn*64+63`, so:
```
cp_wait<0>(); __syncthreads();
for (int h = 0; h < 2; ++h) {
    if (wn == h)                                  // warp-uniform
        for (int i = 0; i < 2; ++i) for (int j = 0; j < 4; ++j)
            wmma::store_matrix_sync(&Csh[wm*32 + i*16][j*16], acc[i][j], 64, wmma::mem_row_major);
    __syncthreads();
    for (int e = tid; e < BM*64; e += THREADS) {   // 32 elements per thread
        const int r = e >> 6, c = e & 63;
        atomicAdd(&C[(size_t)(bm + r)*N + bn + h*64 + c], Csh[r][c]);
    }
    __syncthreads();
}
```
Every C element is still written by exactly 2 blocks (one per `blockIdx.z`), and the launcher memset stays.

## 5. Gates before submitting
- `Launch Statistics / Occupancy` must show **Block Limit Shared Mem >= 2** and `Achieved Active Warps Per SM` ≈ 16 (two blocks of 8 warps). If shared memory still limits it to 1 block, report that instead of shipping.
- `Local Memory Spilling Requests` should stay 0 and registers <= 128 (fragments 88 + ~20 live).
- Correctness: 8x8 tiles x 2 k-splits = 128 blocks, KTILES = 4096 exact, no tails in M, N or K.
- Judge by counters (occupancy, tensor-pipe %, stall ratios), not ncu durations: round 9 measured 3.01 ms in ncu and scored 4.94 ms.

## 6. Trade-off you are accepting
L2 read traffic rises from 6.0 GB to 8.0 GB (A read by 8 column blocks, B by 8 row blocks) and there are 4x more barriers per block; the bet is that a co-resident block fills those gaps. If the profile shows `lts__throughput` above ~85 % or the tensor pipe below 61 %, say so.

## 7. Pitfalls
- Do not change the A/B unit *patterns* beyond the counts given, do not touch `LDB`, `ldm = 16`, `struct Pipe`, the fragment schedule or the loop order.
- Keep `+kbase` on both `Ap` and `Bp` (round 4 was rejected twice for dropping it on B).
- `using namespace nvcuda;` must be inside every device helper that names `wmma` (round 1 failed to compile on this).
- `cp_wait`, `cp_commit`, `__syncthreads()` must never sit in divergent code; `if (do_load)` and `if (wn == h)` are warp-uniform.
- `wmma::store_matrix_sync` takes `ldm = 64` here (staging row length), not N.
