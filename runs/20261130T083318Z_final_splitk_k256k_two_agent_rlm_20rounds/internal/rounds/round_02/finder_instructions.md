
Rebuild `gemm_kernel` on top of the round-1 kernel (keep the same cp.async pipeline skeleton, helpers `cp16/cp_commit/cp_wait`, `stage_A/stage_B`, `cudaFuncSetAttribute`, `__launch_bounds__`). Two things change: the tile becomes **128x128 with split-K=2** (the kernel is L2-traffic limited) and the block grows to **512 threads / 16 warps** (only 2 warps per scheduler today). Keep the literal name `gemm_kernel` and the `launch_gemm(A,B,C,stream)` signature.

## 1. Constants
```
M=1024,N=1024,K=262144
BM=128, BN=128, BK=32
THREADS=512                 // 16 warps, 4x4 warp grid, warp tile 32x32
SPLITK=2, KSPLIT=K/2=131072, KTILES=KSPLIT/BK=4096
STAGES=4
LDA=BK+8=40, LDB=BN+8=136
A_TILE=BM*LDA=5120, B_TILE=BK*LDB=4352     // halves
SMEM_BYTES=STAGES*(A_TILE+B_TILE)*2 = 75776
```
Grid: `dim3(N/BN, M/BM, SPLITK) = (8,8,2)` -> 128 blocks. Each block owns rows `bm=blockIdx.y*128`, cols `bn=blockIdx.x*128`, and the k-range `kz*KSPLIT .. +KSPLIT` with `kz=blockIdx.z`; the global k offset of tile kt is `k0 = kz*KSPLIT + kt*BK`.

## 2. Per-stage copies (now exactly one chunk per thread each)
```
int c = tid;
// A: 128 rows x 32 halves = 512 chunks of 8 halves
int ra = c >> 2, qa = (c & 3) << 3;
cp16(smA(s) + ra*LDA + qa, A + (size_t)(bm+ra)*K + k0 + qa);
// B: 32 rows x 128 halves = 512 chunks of 8 halves
int rb = c >> 4, qb = (c & 15) << 3;
cp16(smB(s) + rb*LDB + qb, B + (size_t)(k0+rb)*N + bn + qb);
```
Same 16-B fully coalesced pattern as round 1; do not change `cp16`.

## 3. Pipeline loop (unchanged shape, STAGES=4)
**Prologue = STAGES-1 = 3 groups in flight**, then
```
for (kt=0; kt<KTILES; ++kt){
   cp_wait<STAGES-2>();     // = cp.async.wait_group 2
   __syncthreads();
   compute(cur);
   const int nt = kt + STAGES - 1;
   if (nt < KTILES) load_stage(nxt, nt);   // uniform branch
   cp_commit();                            // always
   cur = (cur+1==STAGES)?0:cur+1; nxt = (nxt+1==STAGES)?0:nxt+1;
}
```
`cp_wait`, `cp_commit` and `__syncthreads()` stay outside divergent code.

## 4. Compute (warp tile 32x32, 4 fragments)
`warp=tid>>5; wm=warp>>2; wn=warp&3;` (wm,wn in 0..3). Fragments `a[2]`, `b[2]`, `acc[2][2]` (32 accumulator registers).
```
#pragma unroll
for (int kk=0; kk<BK; kk+=16){        // 2 steps
  for i in 0..1: wmma::load_matrix_sync(a[i], smA(cur)+(wm*32+i*16)*LDA+kk, LDA);
  for j in 0..1: wmma::load_matrix_sync(b[j], smB(cur)+kk*LDB+(wn*32+j*16), LDB);
  for i,j:       wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);
}
```
`ldm` is LDA=40 / LDB=136 — never 32 or 128. LDA=40 and LDB=136 keep `ldmatrix` wavefronts ideal (bank step 20 resp. 4 words over 8 rows).

## 5. Epilogue: split-K reduction through the (now dead) pipeline buffer
No partials in DRAM and no extra kernel. C is zeroed by the launcher and each of the 2 split-K blocks reduces its tile with `atomicAdd` (result unused -> `RED.ADD.F32`).
```
__syncthreads();                                  // pipeline buffers free
float (*Csh)[BN] = reinterpret_cast<float(*)[BN]>(smem);   // 128*128*4 = 65536 B <= 75776
for i,j: wmma::store_matrix_sync(&Csh[wm*32+i*16][wn*32+j*16], acc[i][j], BN, wmma::mem_row_major);
__syncthreads();
for (int e=tid; e<BM*BN; e+=THREADS){
   int r=e>>7, c=e&127;
   atomicAdd(&C[(size_t)(bm+r)*N + bn + c], Csh[r][c]);
}
```
Keep `BN` (128 floats = 512 B) as the staging ldm so every row stays 32-B aligned; the 16-way shared bank conflict here happens once per kernel and is irrelevant. Global addresses are consecutive floats per warp -> coalesced. In `launch_gemm` call `cudaMemsetAsync(C, 0, (size_t)M*N*sizeof(float), stream)` **before** the launch, in the same stream, every call.

## 6. Why (round-1 profile, 6.645 ms)
- L2 is the limit: `lts__throughput` 71.7 %, 19.3 GB of L2 reads for a 12.9 GB ideal, DRAM only 39.5 %. L2 bytes per MAC scale as 1024*(1/BM+1/BN) B/cycle/SM: 24 for 128x64, **16 for 128x128** — a 1.5x cut, which is why the tile doubles and split-K=2 keeps 128 blocks (64 tiles alone would use 45 % of the SMs).
- Occupancy is 16.7 % (8 warps/SM = 2/scheduler) with `math_pipe_throttle` 4.2 + `barrier` 2.4 + `wait` 1.97 + `short_scoreboard` 1.07 per issue; 512 threads give 16 warps/SM (4/scheduler) at ~90 registers.
- Shared reads per MAC stay 0.125 B/MAC (warp tile 32x32), shared writes drop 35 % (0.031 vs 0.048 B/MAC) from the bigger tile; BK=32 with 4 stages keeps the same 18944 B per stage so the pipeline gets deeper (3 groups in flight instead of 1).

## 7. Pitfalls
- Round 1 failed to compile because a device helper used `wmma::` without `using namespace nvcuda;` in scope: put it inside every helper that names `wmma`.
- Dynamic shared memory > 48 KB needs `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES)`; SMEM_BYTES is now 75776.
- Registers: `__launch_bounds__(512)`; acc+a+b = 64 registers, keep the rest lean (~90 total). No spills allowed.
- Every C element must be written exactly twice (once per `blockIdx.z`); do not add a `kz==0`-only store path.
- No tail handling: 1024/128 = 8, KSPLIT/BK = 4096 exact.
- Do not read or write A/B; do not branch on values.
