
Rewrite `gemm_kernel` as a 3-stage `cp.async`-pipelined WMMA GEMM with a 128x64 tile and padded shared memory. Keep the file's namespace/include layout, the literal kernel name `gemm_kernel`, the `launch_gemm(A,B,C,stream)` signature, and the fixed shape M=N=1024, K=262144.

## 1. New constants (replace the old 64x64/128-thread ones)
```
constexpr int M=1024, N=1024, K=262144;
constexpr int BM=128, BN=64, BK=64;      // 8x16 = 128 blocks, no M/N tail
constexpr int THREADS=256;               // 8 warps, warp grid 4x2, warp tile 32x32
constexpr int STAGES=3;
constexpr int LDA=BK+8, LDB=BN+8;        // 72 halves = 144 B: kills the bank conflicts
constexpr int SMEM_BYTES = STAGES*(BM*LDA + BK*LDB)*sizeof(__half);  // 82944 B
constexpr int KTILES = K/BK;             // 4096, exact, no tail
```
Use one dynamic buffer: `extern __shared__ __align__(128) __half smem[];` with
`half* smA(int s){return smem + s*(BM*LDA + BK*LDB);}` and `smB(s) = smA(s) + BM*LDA`.
In `launch_gemm` call `cudaFuncSetAttribute(gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES)` once, then `gemm_kernel<<<dim3(N/BN, M/BM), THREADS, SMEM_BYTES, stream>>>(A,B,C)`. Static `__shared__` cannot exceed 48 KB, so the tile must be dynamic.

## 2. 16-byte async copies
```cpp
__device__ __forceinline__ void cp16(void* dst, const void* src){
  unsigned s = (unsigned)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0],[%1],16;\n"::"r"(s),"l"(src)); }
__device__ __forceinline__ void cp_commit(){ asm volatile("cp.async.commit_group;\n"); }
template<int N2> __device__ __forceinline__ void cp_wait(){ asm volatile("cp.async.wait_group %0;\n"::"n"(N2)); }
```
Per stage, each thread issues 6 copies (A: 4, B: 2), all 16 B, fully coalesced (8 consecutive threads cover one 128 B row segment):
```cpp
// stage buffer s, k-tile index kt  (k0 = kt*BK)
#pragma unroll
for (int i=0;i<4;++i){ int c=tid+i*THREADS; int r=c>>3, q=(c&7)<<3;      // A: 1024 chunks
  cp16(smA(s)+r*LDA+q, A + (size_t)(bm+r)*K + k0 + q); }
#pragma unroll
for (int i=0;i<2;++i){ int c=tid+i*THREADS; int r=c>>3, q=(c&7)<<3;      // B: 512 chunks
  cp16(smB(s)+r*LDB+q, B + (size_t)(k0+r)*N + bn + q); }
```

## 3. Main loop — single barrier per stage
```
for s in 0..STAGES-2: load_stage(s, s); cp_commit();          // 2 prologue groups
for (kt=0; kt<KTILES; ++kt){
   cp_wait<STAGES-2>();          // <=1 group in flight -> tile kt is complete
   __syncthreads();              // also protects the buffer we are about to refill
   compute(stage = kt % STAGES);
   int nt = kt + STAGES-1;
   if (nt < KTILES) load_stage(nt % STAGES, nt);
   cp_commit();                  // ALWAYS executed (empty group at the tail)
}
```
`cp_wait`, `cp_commit` and `__syncthreads()` must stay outside any thread-divergent branch. `if (nt<KTILES)` is uniform (depends only on `kt`), so it is safe. Do not put a second `__syncthreads()` after compute.

## 4. Compute
`warp=tid/32, lane=tid%32, wm=warp/2 (0..3), wn=warp%2 (0..1)`, `bm=blockIdx.y*BM`, `bn=blockIdx.x*BN`.
Fragments: `a[2]` matrix_a row_major, `b[2]` matrix_b row_major, `acc[2][2]` accumulator (32 registers). Inside `compute(cur)`:
```
#pragma unroll
for (int kk=0; kk<BK; kk+=16){                       // 4 steps
  for i in 0..1: wmma::load_matrix_sync(a[i], smA(cur)+(wm*32+i*16)*LDA+kk, LDA);
  for j in 0..1: wmma::load_matrix_sync(b[j], smB(cur)+kk*LDB+(wn*32+j*16), LDB);
  for i,j:       wmma::mma_sync(acc[i][j], a[i], b[j], acc[i][j]);   // 16 HMMA per warp per stage
}
```
`ldm` must be `LDA`/`LDB` (72), never 64.

## 5. Epilogue
Store the accumulators straight to global C, no shared staging, no syncwarps:
`wmma::store_matrix_sync(&C[(size_t)(bm+wm*32+i*16)*N + (bn+wn*32+j*16)], acc[i][j], N, wmma::mem_row_major);`
for all four (i,j). Offsets are multiples of 16 elements, so the 256-bit alignment requirement holds. If this does not build or the checker fails, fall back to the round-0 path unchanged (`__shared__ float Cs[8][16][16]`, store fragment, `__syncwarp`, scalar copy) — nothing else may change.

## Evidence (round-0 profile, 38.83 ms)
DRAM reads are already minimal (1.07 GB = 27.7 GB/s, L2 hit 93.7%) — the kernel is pure latency/issue bound: tensor pipe only 3.58 % of peak, `long_scoreboard` 13.79 warps per issue (no `cp.async`: `ldgsts.sum`=0, synchronous load -> shared store -> barrier), 1.07e9 shared-load bank conflicts (20-way, from `As[64][16]`, i.e. 32 B stride), issue slot busy 9.2 %, 128-thread blocks giving only 8 warps/SM. The new config gives 4x more MACs per block, 16 B copies, conflict-free shared reads and 3 stages of load in flight.

## Pitfalls
- Do not keep the old `As[64][16]` / `BN`-stride layouts or the old 64x64 tile: the padding to 72 is the whole point.
- One `__syncthreads()` per k-tile only; the pattern above is correct because the wait+barrier precede the refill of the buffer just consumed.
- Registers: keep `__launch_bounds__(256)`; 1 block/SM (83 KB shared) is expected and fine — 128 blocks cover 142 SMs.
- No tail handling is needed (K/BK=4096, M/BM=8, N/BN=16 exactly).
- Accumulate in FP32 and write every C element exactly once.
