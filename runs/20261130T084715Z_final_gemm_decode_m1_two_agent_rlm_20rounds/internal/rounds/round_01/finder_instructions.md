GOAL: the kernel is DRAM-bound and reads B exactly once already (dram__bytes_read = 469.9 MB = K*N*2), but it only reaches 65.7 % of DRAM peak (598 GB/s of ~911 GB/s). Fix bandwidth efficiency, not traffic. Keep reading B exactly once.

EVIDENCE (round 0 profile, 0.781 ms):
- SharedMemoryConflicts rule: 58.7 M bank conflicts, 20-way average, 79.9 % of shared-load wavefronts; UncoalescedSharedAccess rule fires (61 % estimated speedup). Cause: `wmma::load_matrix_sync(b[j], &Bs[0][wn*32+j*16], BN)` with BN=64 -> a 16x16 FP16 tile whose rows are 128 B apart, i.e. stride = 32 banks, so every column access is a 16-way conflict.
- Exposed load latency: 1.13 IPC, 0.36 eligible warps/scheduler, "No Eligible" 71.6 %; plain `Bs[r][c] = B[...]` synchronous copies with `__syncthreads()` on both sides, no cp.async.
- Occupancy: 128 threads/block, 448 blocks total = 0.45 waves/SM, achieved occupancy 26 %.
So the new design must (a) load B into shared with a conflict-free fragment stride, (b) prefetch B asynchronously, (c) use many more blocks.

NEW DESIGN (all compile-time constants, only this shape):
- N tile per block BN = 1024 columns, split-K = 32: `grid = dim3(N/1024 = 28, 32)`, 256 threads (8 warps), block (bn,ks): n0 = bn*1024, k range [ks*256, ks*256+256) = 896 blocks, ~6.3 blocks/SM.
- Shared: `__shared__ __align__(16) __half As[256][8];` (4 KB, the A slice for this block's 256 k values) and `__shared__ __align__(16) __half Bs[2][8][1024];` (2 stages x 16 KB = 32 KB). Plus 1 KB float scratch for the epilogue. ~38 KB/block -> 2 blocks/SM, 16 warps/SM. Registers fit (65536/512 threads = 128/thread): declare `__launch_bounds__(256, 2)`.
- Load A once per block, before the k loop, with `cp.async.cg` 16 B: thread t copies `A + (size_t)(k_begin+t)*K` -> `&As[t][0]` (one 16-B chunk, since 8 halves of row k are exactly what the k-slice needs; k rows are 16 KB apart so this is one 16-B request per thread - it is 4 KB/block, fine).
- Main loop: 32 iterations kt = 0..31, BK = 8 k-values per stage. Double-buffered cp.async pipeline:
  * before the loop: prefetch kt=0 into stage 0 (each of the 256 threads copies one 16-B chunk: element e = tid*8, kk = e/1024, col = e%1024 -> src `B + (size_t)(k_begin+kk)*N + n0 + col*8`, dst `&Bs[0][kk][col*8]`), `cp.async.commit_group()`.
  * loop body for kt (stage s = kt&1): issue the prefetch of kt+1 into stage s^1 with the same pattern (skip if kt+1==32), `cp.async.commit_group()`, then `cp.async.wait_group(1)`, `__syncthreads()`, compute, `__syncthreads()` (the second barrier is required: the next iteration's prefetch overwrites the stage just consumed).
  * Use raw PTX (`cp.async.cg.shared.global [%0], [%1], 16;` with `__cvta_generic_to_shared`) or `__pipeline_memcpy_async`; 16 B per thread, 2048 halves per stage = exactly 256 threads x 8 halves, no loop and no tail.
- Compute: warp w handles the 128 contiguous columns [w*128, w*128+128) of the tile, i.e. 8 `wmma::fragment<accumulator,16,16,16,float>` accumulators acc[8], filled with 0 before the loop. Per stage, for kk2 = 0..7:
  `wmma::load_matrix_sync(a, &As[kt*8+kk2][0], 8);`      // ld = 8 halves = 16 B
  `wmma::load_matrix_sync(b, &Bs[s][kk2][w*128 + kk2*16], 1024);`  // ld = 1024 halves = 2048 B
  `wmma::mma_sync(acc[j], a, b, acc[j]);` for j = 0..7.
  The B fragment pointer must step by 16 columns per kk2 (b[k] = B[k, n0+... ] as row-major A-operand of A*B, so the fragment's row stride is BN=1024 and its column base is w*128 + kk2*16). This makes every lane read its 8 halves from one contiguous 16-B run: the 32 lanes of a fragment load cover 512 B of 2 adjacent rows -> conflict-free (4-way per row, which is the 128-bit minimum), replacing the 16-way conflict of round 0. All pointers are 16-B aligned (all offsets are multiples of 8 halves, ld multiples of 8 halves).
  Keep the A operand (ld=8) load once per kk2 and reuse it for all 8 j (A is a single row -> maximum reuse).
- Epilogue: write partial sums, not C. `P[ks*N + n]` float, 32 x 28672 floats = 3.67 MB, one row per split. For each j use `wmma::store_matrix_sync(&Cs[0][0], acc[j], 16, wmma::mem_row_major)` into the 16x16 float scratch (1 KB, reuse As or a separate buffer, one per warp to avoid cross-warp races), `__syncwarp()`, then lanes 0..15 write `P[ks*N + n0 + w*128 + j*16 + lane] = Cs[0][lane]` (row 0 only, M=1).
- Add a second kernel `reduce_kernel`: grid 28 blocks x 256 threads, each thread sums P[0*N+idx] .. P[31*N+idx] for 4 consecutive n (float4 stores) and writes C[idx]; launch it on the same stream right after gemm_kernel in launch_gemm. Covers all N exactly once.
- Buffer: allocate P once with a lazily-initialised `static float* P = nullptr; if (!P) cudaMalloc(&P, 32LL*N*sizeof(float));` inside launch_gemm. No cached data across launches, only the allocation.

KEEP: the literal `gemm_kernel` name, the `launch_gemm(const __half*, const __half*, float*, cudaStream_t)` signature, M/N/K constants, no library calls, no input mutation, no value-dependent branching.

PITFALLS: N = 28*1024 and K = 32*256 exactly, so no tails and no masking anywhere - do not copy the baseline's ROW_TAIL logic. Do not put the reduction inside gemm_kernel (a grid-wide barrier is not allowed); use the separate kernel. Do not use `wait_group(0)` (it serialises the pipeline) and do not drop the second `__syncthreads()` (race between cp.async writes and mma reads). If the build reports >128 registers, keep 8 accumulators but reduce the epilogue scratch instead of splitting the j loop (splitting j would re-read B).