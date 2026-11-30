
Keep round 2's kernel structure (cp.async helpers `cp16/cp_commit/cp_wait`, `stage_A/stage_B`, dynamic smem + `cudaFuncSetAttribute`, split-K epilogue through the shared pipeline buffer with `atomicAdd`, `cudaMemsetAsync` of C in `launch_gemm`). Change **the tile to 128x256 with split-K=4 and the warp tile to 32x64**. Same literal name `gemm_kernel`, same `launch_gemm(A,B,C,stream)` signature.

## 1. Constants
```
M=1024,N=1024,K=262144
BM=128, BN=256, BK=32
THREADS=512                // 16 warps, 4x4 grid, warp tile 32x64 (8 fragments, 64 acc regs)
SPLITK=4, KSPLIT=K/4=65536, KTILES=KSPLIT/BK=2048
STAGES=3
LDA=BK+8=40, LDB=BN+8=264
A_TILE=BM*LDA=5120, B_TILE=BK*LDB=8448      // halves
SMEM_BYTES=STAGES*(A_TILE+B_TILE)*2 = 81408
```
Grid `dim3(N/BN, M/BM, SPLITK) = (4,8,4)` = 128 blocks, one wave. `bn=blockIdx.x*BN`, `bm=blockIdx.y*BM`, `kbase=blockIdx.z*KSPLIT`, global k of tile kt is `k0=kbase+kt*BK`.

## 2. Copies per stage (16 B, fully coalesced)
```
// A: 128 rows x 32 halves = 512 chunks -> 1 per thread
int ra = tid >> 2, qa = (tid & 3) << 3;
cp16(smA(s) + ra*LDA + qa, A + (size_t)(bm+ra)*K + k0 + qa);
// B: 32 rows x 256 halves = 1024 chunks -> 2 per thread
for (int i=0;i<2;++i){ int c=tid+i*THREADS; int rb=c>>5, qb=(c&31)<<3;
  cp16(smB(s) + rb*LDB + qb, B + (size_t)(k0+rb)*N + bn + qb); }
```

## 3. Pipeline
Prologue = STAGES-1 = 2 groups, then per iteration: `cp_wait<STAGES-2>()` (= `wait_group 1`), `__syncthreads()`, `compute(cur)`, `if (nt<KTILES) load_stage(nxt,nt);`, `cp_commit();` (always), advance `cur`/`nxt`. All of wait/commit/sync outside divergent code.

## 4. Compute: warp tile 32x64
`warp=tid>>5; wm=warp>>2; wn=warp&3;` -> rows `wm*32`, cols `wn*64`. Fragments `a[2]` (matrix_a), `b[4]` (matrix_b), `acc[2][4]` (64 registers).
```
#pragma unroll
for (int kk=0; kk<BK; kk+=16){          // 2 steps
  for i in 0..1: wmma::load_matrix_sync(a[i], smA(cur)+(wm*32+i*16)*LDA+kk, LDA);
  for j in 0..3: wmma::load_matrix_sync(b[j], smB(cur)+kk*LDB+(wn*64+j*16), LDB);
  for i in 0..1: for j in 0..3: wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
}
```
6 `ldmatrix` per 8 HMMA instead of 4 per 4. `ldm` is LDA=40 / LDB=264 — never 32/256 (264 halves = 132 words, 132%32=4, keeps the shared wavefronts ideal; 40 halves = 20 words is ideal too).

## 5. Epilogue: two half-tiles through the dead pipeline buffer
The staging tile is 128x128 floats = 65536 B <= 81408, so do it in two halves (columns 0-127 then 128-255).
```
cp_wait<0>(); __syncthreads();
float (*Csh)[128] = reinterpret_cast<float(*)[128]>(smem);
for (int h=0; h<2; ++h){
  for i in 0..1: for j in 0..3: if ((wn*64+j*16) >= h*128 && (wn*64+j*16) < (h+1)*128)
      wmma::store_matrix_sync(&Csh[wm*32+i*16][wn*64+j*16-h*128], acc[i][j], 128, wmma::mem_row_major);
  __syncthreads();
  for (int e=tid; e<BM*128; e+=THREADS){            // 32 elements per thread
     int r=e>>7, c=e&127;
     atomicAdd(&C[(size_t)(bm+r)*N + bn + h*128 + c], Csh[r][c]); }
  __syncthreads();
}
```
Keep `cudaMemsetAsync(C,0,(size_t)M*N*sizeof(float),stream)` before the launch, every call (4 blocks now contribute to each element).

## 6. Evidence (round-2 profile, 6.646 ms, 3.89 ms of kernel time)
- The kernel is memory-system limited, not DRAM limited: L2 60 % of peak, 12.9 GB of L2 reads against a 1.07 GB ideal, DRAM 41.9 %, tensor pipe 62.8 %. L2 bytes/MAC = 1024*(1/BM+1/BN): 16 now, **12 with 128x256**; total L2 reads drop from 12.9 GB to 6.0 GB (A read 4x, B 8x instead of 8x/8x) and DRAM from 1.48 GB back to the 1.07 GB ideal, because all 128 blocks run in one wave and the reuse window stays small.
- Shared traffic per MAC drops 25 % (0.047 vs 0.0625 B/MAC of reads, 0.023 vs 0.031 B/MAC of cp.async writes) and the number of pipeline iterations halves (2048 vs 4096 per block), so the `__syncthreads()` + loop overhead per MAC halves — `barrier` is the second stall in round 2 (3.82 per issue) after `math_pipe_throttle` (7.64).
- 64 accumulator registers per thread still fit: 512 threads x ~110 regs = 56 K of the 64 K register file, one block/SM (81 KB smem) = 16 warps/SM.

## 7. Pitfalls
- Put `using namespace nvcuda;` inside every device helper that names `wmma` (round 1 failed to compile on exactly that).
- `cudaFuncSetAttribute(..., MaxDynamicSharedMemorySize, SMEM_BYTES)` with SMEM_BYTES=81408 (> 48 KB) before the launch.
- Register budget: `__launch_bounds__(512)`; keep it <= 128 regs/thread, no local-memory spills (64 acc + 24 fragment regs is the bulk).
- Every C element is written by exactly 4 blocks; do not add a `blockIdx.z==0`-only path, and never skip the memset.
- No tail handling: 1024/128=8, 1024/256=4, KSPLIT/BK=2048 exact.
- Do not reorder the grid dims: `blockIdx.x` must stay the 256-wide N index so consecutive blocks share the same A rows.
