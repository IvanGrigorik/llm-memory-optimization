
Round 1 (0.232 ms) is DRAM-optimal (23.8 MB read = exactly the weights, read once) but instruction-bound: 121M warp instructions, 90M of them FFMA. 4-bit weights were expanded to fp32 in shared memory and multiplied with fp32 FFMA -> the FP32 pipe needs ~80 us minimum, and with only 64-thread blocks (2 warps, 154 regs/thread, theoretical occupancy 12.5%) the achieved IPC is 0.9. Do not tune that structure further: replace the arithmetic with FP16 tensor-core `mma.sync.aligned.m16n8k16`.

KEY PRECISION INSIGHT (use it): the accuracy check allows error <= sum_k|x*w|/1024 = 9.77e-4 * sum|x*w|, while rounding a weight to FP16 costs at most 2^-11*|w| = 4.9e-4 relative in the worst case. So the dequantized weight (q*s) may be stored as FP16 in shared memory, folded scale included. x is already FP16 (exact). Keep fp32 accumulators, one final __float2half_rn. Do NOT use fp16 accumulation.

KEEP: `prepare_w4a16_weights` unchanged (plain D2D copy), the generic `w4a16_gemm_fallback_kernel` for other shapes, and the literal main kernel name `w4a16_gemm_kernel`.

STRUCTURE: grid = (n/32), block = 256 threads (8 warps). Block tile = all 64 rows x 32 columns; k staged in chunks KC=64.
Shared (per block, ~16 KB):
  __shared__ __half sA[64][72];   // [row][kk]  x tile, 72 = KC+8 padding
  __shared__ __half sB[32][72];   // [block-local col][kk]  dequantized weights, scale folded, fp16
  __shared__ __half ss[32][32];   // per-column scales, loaded once per block
Warp/lane mapping (exact, do not change): lane = threadIdx.x & 31, warp = threadIdx.x >> 5; gid = lane >> 2 (0..7), tig = lane & 3 (0..3). Warp `w` owns m-tile rows 16*(w&3) .. +15 and n-tiles nt=0,1 -> block-local columns 16*(w>>2) + 8*nt + (0..7). Each thread: 8 fp32 accumulators (2 n-tiles x 4).

STAGING per k-chunk (with register prefetch of the NEXT chunk, same idea as round 1):
  x: 4096 halves per chunk / 256 threads = 2 x uint4. For i=0,1: e = threadIdx.x + 256*i; row = e>>3; part = e&7; load uint4 from x + row*k + k0 + part*8 (16 B, 8 consecutive threads cover one 128 B row segment -> coalesced), store to &sA[row][part*8] (16-B aligned because 72 halves = 144 B is a multiple of 16). Use 0 for rows >= m.
  weights: 2048 weights per chunk / 256 threads = 8 nibbles = exactly 1 uint32. col = threadIdx.x & 31, q = threadIdx.x >> 5 (0..7): word = packed_w[(col0+col)*(k/8) + k0/8 + q], scale = ss[col][k0/128]. Convert: for b in 0..7: qv = (int)((word >> 4*b) & 15) - 8; sB[col][8*q + b] = __float2half_rn((float)qv * scale). Pack pairs with __floats2half2_rn and store 4 x 32-bit halves to sB[col][8q..8q+7] (stride 72 halves keeps consecutive col in different banks).
  Load `ss` ONCE before the k loop (32 columns x k/128 groups, strided global reads are otherwise repeated every stage and cost ~180 MB of L2 sectors).
  Loop body order (as in round 1): __syncthreads(); write the prefetched registers into sA/sB; __syncthreads(); issue the next chunk's 2 uint4 + 1 uint32 global loads into registers; run the 4 k16 steps below.

COMPUTE, 4 steps per chunk (kb = 0,16,32,48), fp16 fragment loads straight from padded shared memory (no ldmatrix needed, the padding makes every one of these conflict free: word index = row*36 + ... and 36*gid mod 32 = 4*gid, so the 8 gids hit banks 4*gid + tig):
  a0 = *(const uint32*)&sA[gid][kb + 2*tig];        // row gid,    k 2*tig..+1
  a1 = *(const uint32*)&sA[gid + 8][kb + 2*tig];    // row gid+8
  a2 = *(const uint32*)&sA[gid][kb + 2*tig + 8];
  a3 = *(const uint32*)&sA[gid + 8][kb + 2*tig + 8];
  for nt in 0,1: lc = 16*(w>>2) + 8*nt + gid;
     b0 = *(const uint32*)&sB[lc][kb + 2*tig];
     b1 = *(const uint32*)&sB[lc][kb + 2*tig + 8];
     asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                  : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                  : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
  Note the A fragment is shared by both n-tiles (load it once per k16 step).
  This mapping is from the PTX ISA m16n8k16 tables: A regs a0..a3 = (row gid/gid+8) x (col 2*tig, 2*tig+8); B regs b0,b1 = (k 2*tig, 2*tig+8) x (col gid); D regs c0..c3 = (row gid, col 2*tig), (row gid, col 2*tig+1), (row gid+8, col 2*tig), (row gid+8, col 2*tig+1). Keep the register order exactly as written.

EPILOGUE: acc[nt][i] belongs to y[row][col0 + 16*(w>>2) + 8*nt + 2*tig + {0,1}] with row = 16*(w&3) + gid (acc[0],acc[1]) or + gid + 8 (acc[2],acc[3]). Write each pair with one 4-B store: *(uint32*)(y + row*n + col) = __half2 bits from __floats2half2_rn. Skip rows >= m. Bound the grid with `if (col0 >= n) return;` and require (m<=64 && n%32==0 && k%128==0 && k>=64) for the fast path, else use the fallback.

BUDGET: 1.4M mma + ~6M LDS + ~5M dequant + staging ~= 14M warp instructions, mma pipe 17 us, DRAM 24 us, L2 read for x ~180 MB. Expect 45-70 us. Use __launch_bounds__(256); aim for <= 64 registers/thread; `#pragma unroll` the 4 k16 steps, do not unroll the 64-iteration k-chunk loop.
