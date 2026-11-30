
Take round 4's kernel (tile 128x256, BK=32, split-K=4, grid 4x8x4, STAGES=3, smem 81408 B, split-K epilogue through the pipeline buffer, `cudaMemsetAsync` of C) and change **only how the 16 warps are laid out and how many there are**: run **1024 threads / 32 warps with a 32x32 warp tile** instead of 512 threads / 16 warps with a 32x64 warp tile. Everything else (tile, k-loop shape, hoisted copy addresses, epilogue, memset) stays. Same literal name `gemm_kernel`, same `launch_gemm` signature.

## 1. The problem this fixes (round-4 profile)
- 124 registers per thread -> ptxas **rematerialises addresses inside the loop**: 543 M issued instructions, i.e. 129 warp-instructions per warp per k-tile where the algorithm needs ~50. Line "const int tid = threadIdx.x" alone shows 18.2 M instructions (4.3 per warp-tile) because the hoisted addresses were recomputed instead of kept in registers.
- Only 4 warps per scheduler: `math_pipe_throttle` 13.0, `barrier` 3.32, `wait` 2.64, `mio_throttle` 2.60 per issue, `warps_eligible` 0.32; tensor pipe 70.1 % of peak.
- With a 32x32 warp tile the accumulator set drops from 64 to 32 registers, which removes the pressure and doubles the warps per scheduler.

## 2. New thread mapping
```
THREADS = 1024                     // 32 warps, __launch_bounds__(1024)
warp = tid >> 5                    // 0..31
wm   = warp >> 3                   // 0..3  (rows: wm*32 .. wm*32+31)
wn   = warp & 7                    // 0..7  (cols: wn*32 .. wn*32+31)
```
Fragments per warp: `a[2]`, `b[2]`, `acc[2][2]` (32 accumulator registers). `kk` loop over `BK/16 = 2` steps, `mma_sync` over i,j (4 HMMA-wmma = 8 HMMA.16816 per tile).
**No fragment double buffering** (no `af[2][2]`): with 8 warps per scheduler the ldmatrix latency is covered by other warps, and the registers must stay free. Drop round 4's `step<CUR>()` A-prefetch scheme; keep the plain form:
```
#pragma unroll
for (int kk=0; kk<BK; kk+=16){
  for i in 0..1: wmma::load_matrix_sync(a[i], sA + (wm*32+i*16)*LDA + kk, LDA);
  for j in 0..1: wmma::load_matrix_sync(b[j], sB + kk*LDB + (wn*32+j*16), LDB);
  for i in 0..1: for j in 0..1: wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
}
```
LDA=40 and LDB=264 stay (both give ideal ldmatrix wavefronts).

## 3. Copies per stage (1024 threads)
```
// A: 128 rows x 32 halves = 512 chunks of 8 halves -> threads 0..511 only
if (tid < 512) { int ra = tid>>2, qa = (tid&3)<<3; cp16o<AOFF(s)>(a_sh, Ap + qa); }   // Ap = A + (bm+ra)*K + kbase+kt*BK
// B: 32 rows x 256 halves = 1024 chunks -> 1 per thread
int rb = tid>>5, qb = (tid&31)<<3; cp16o<BOFF(s)>(b_sh, Bp + qb);                     // Bp = B + (kbase+rb+kt*BK)*N + bn
```
`if (tid < 512)` is warp-uniform, so `cp_commit` and `cp_wait` stay outside it. Per-thread global pointers are `A + (size_t)(bm+ra)*K + qa` (only for tid<512) and `B + (size_t)(kbase+rb)*N + bn + qb`, advanced by `BK` / `BK*N` per tile; shared byte offsets for the 3 stages are compile-time constants (`A_BYTES`, `B_BYTES` as in round 4). **Do not** drop the `+kbase` on the B row pointer — that exact omission caused an illegal access / wrong results in round 4's first two submissions.

## 4. Keep unchanged
STAGES=3, 2 prologue groups, one `cp_wait<1>()` + one `__syncthreads()` per k-tile, unconditional `cp_commit()`, KSPLIT=65536, `kbase = blockIdx.z*KSPLIT`, grid `dim3(4,8,4)`, and the epilogue: `cp_wait<0>()`, two 128-column halves of `Csh[128][128]` floats staged in the dead pipeline buffer (64 KB <= 81408), `atomicAdd` into C, plus the launcher's `cudaMemsetAsync(C,0,M*N*4,stream)`. With 32 warps the epilogue covers the same 128x256 tile: `col = wn*32 + j*16`, predicate on `col` for each half, and the `Csh` element loop becomes `for (int e=tid; e<BM*128; e+=1024)`.

## 5. Register budget — the point of the change
`__launch_bounds__(1024)` forces ptxas to fit **64 registers/thread** (1024 x 64 = 65536). Budget: `acc` 32 + `a` 8 + `b` 8 = 48, leaving ~16 for the hoisted pointers/offsets and the loop. Keep every hoisted value a scalar. Verify after building that the kernel reports <= 64 registers and that the profile shows `Local Memory Spilling Requests = 0` and no `LDL/STL` in the inner loop. If it cannot be done without spills, do **not** ship a spilling kernel: fall back to 512 threads / 16 warps with the round-4 32x64 warp tile and keep everything else as described here.

## 6. Expected gain
Same block tile, so L2 traffic per MAC is unchanged (12 B/MAC, L2 51.6 % of peak, DRAM 36.5 %) and shared-read traffic rises only 33 % (0.094 -> 0.117 B/MAC) against an LSU at 26 %. The tensor pipe (70 % busy) is fed by 8 warps per scheduler instead of 4, and instructions per MAC drop because the register pressure that forced rematerialisation is gone: 129 -> ~40 warp-instructions per warp-tile (half the MACs each).

## 7. Pitfalls
- Put `using namespace nvcuda;` inside every device helper that names `wmma` (round 1 failed to compile on exactly this).
- `cudaFuncSetAttribute(..., MaxDynamicSharedMemorySize, 81408)` before the launch; 81408 > 48 KB.
- Never let `cp_wait`, `cp_commit` or `__syncthreads()` sit inside a divergent branch.
- Every C element must be written by exactly 4 blocks (one per `blockIdx.z`); never skip the memset.
- No tails: 1024/128=8, 1024/256=4, 1024 threads = 4x8 warps, KSPLIT/BK=2048.
- Do not change the layouts/padding (LDA=40, LDB=264) or the tile size in this round.
