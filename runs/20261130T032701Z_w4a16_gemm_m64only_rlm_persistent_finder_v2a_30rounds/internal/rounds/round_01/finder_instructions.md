
GOAL: replace the baseline's one-thread-per-column, scalar, stride-`k/8`-apart design with a blocked kernel that reads every weight exactly once, coalesced and vectorized, and reuses it over all 64 rows. Measured facts: weights are 21.5 MB, so DRAM floor is ~26 us; the baseline takes 5475 us because each thread walks a column of W (2048 B stride between lanes => 32 sectors per request) and re-reads x from global for every column.

There are two pieces.

## 1. prepare_w4a16_weights: repack both tensors (untimed, may launch kernels, must not touch qweight/scales)

Repack to a k-major layout so that a warp reading 32 neighbouring columns at the same k gets contiguous memory.

Let G32 = k/32 = 128, NW = k/8 = 512, NG = k/128 = 32.
  packed_w[((size_t)g * n + c) * 4 + j] = qweight[(size_t)c * NW + g*4 + j]   for g<G32, j<4
  packed_s[(size_t)gg * n + c]          = scales[(size_t)c * NG + gg]         for gg<NG
Sizes are unchanged (n*NW uint32, n*NG half). Two trivial kernels, e.g. grid (ceil(G32/64), n), block 64, one uint4 copied per thread:
  uint4 v = reinterpret_cast<const uint4*>(qweight + (size_t)c*NW)[g];
  reinterpret_cast<uint4*>(packed_w)[(size_t)g*n + c] = v;      // writes are strided, that is fine, it runs once
Every packed_w column-group is 16 B aligned, which the main kernel relies on. Nibble order inside a word is untouched: nibble i (bits 4i..4i+3) is weight k = 8*word + i.

## 2. w4a16_gemm_kernel (keep this literal name)

Fixed shape: M=64, K=4096. Use `constexpr int M=64, K=4096, CT=32;` and keep reading n at run time.
Launch: grid = n/CT = 344 blocks, block = 128 threads (4 warps). n is a multiple of 32.

Thread mapping (this is the important part):
 - warp w (0..3) owns rows 16w .. 16w+15  ->  R = 16 rows per thread
 - lane l owns column c0 + l, where c0 = blockIdx.x*CT  ->  C = 1 column per thread
 - 16 fp32 accumulators acc[16] plus 16 fp32 group accumulators gacc[16].

Shared memory: float xs[2][64][36] (double buffered, 18.4 KB per block; the 36-float row stride keeps stores bank-conflict free, and reads are broadcasts so the pad costs nothing). k-chunk = 32 (one uint4 of weights per column per chunk), 128 chunks.

Per chunk g (k0 = 32g), per thread:
  uint4 q = reinterpret_cast<const uint4*>(packed_w)[(size_t)g*n + col];   // 512 B per warp, fully coalesced 128-bit
Dequantise each of the 4 words with the fp16 "magic number" trick. For word q with nibbles n0..n7:
  // lop3 immLut 0xEA computes (a & b) | c
  #define SPREAD(v,t) asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t) : "r"(v), "r"(0x000F000Fu), "r"(0x64006400u))
  SPREAD(q,        a);  // half2(1024+n0, 1024+n4)
  SPREAD(q >> 4,   b);  // half2(1024+n1, 1024+n5)
  SPREAD(q >> 8,   c);  // half2(1024+n2, 1024+n6)
  SPREAD(q >> 12,  d);  // half2(1024+n3, 1024+n7)
then subtract 1032 from both halves (__hsub2 with __float2half(1032.f), or `sub.f16x2`) to get exactly (n-8), and split each half2 with __low2float/__high2float. Register order must be w[0..7] = lo(a),hi(a),lo(b),hi(b),lo(c),hi(c),lo(d),hi(d) so that w[i] is the weight of k = k0+8j+i.
Then, for each of the 16 rows, 2 x LDS.128 loads (xs[buf][r][8j..8j+3], [+4..+7]) and 8 FFMA: 32 LDS + 128 FFMA per word, 128 LDS + 512 FFMA per chunk. Do NOT multiply by the scale per weight.

Scale: it is constant over each 128-k group, so apply it per group. Loop as 32 groups x 4 chunks:
  float scale = __half2float(packed_s[(size_t)gg*n + col]);   // coalesced 64 B per warp
  ... 4 chunks accumulate into gacc[] ...
  for r: acc[r] += scale * gacc[r]; gacc[r] = 0.f;            // 16 fma, once per 128 k

x staging, double buffered, prefetch one chunk ahead so the global load overlaps the FFMA of the current chunk:
  for each chunk g:  (1) issue the loads for chunk g+1 into registers (2 x uint4 per thread: t -> r = t>>2, kk = (t&3)*8 for rows 0..31, then the same for rows 32..63, i.e. x + (r*4096 + k0 + kk) as uint4 = 8 halves), (2) run the dequant+FFMA of chunk g from xs[g&1], (3) convert the 8 halves to 8 floats and write 2 x STS.128 to xs[(g+1)&1][r][kk..kk+7], (4) __syncthreads(). Guard the g+1 load/store when g == 127 and pre-stage chunk 0 before the loop.

Epilogue: 16 half stores, y[(16w+r)*n + col] = __float2half_rn(acc[r]); lanes cover 32 consecutive columns so each warp store is 64 contiguous bytes.

Launch config: __launch_bounds__(128, 5); const __restrict__ pointers; use __ldg for packed_w/packed_s. Total instruction mix is ~1.4 FFMA-equivalents per MAC, so expect ~90-130 us (45-60x). The 344-block grid leaves a ~1.2x tail imbalance (344 = 2*142+60); do not try to fix that this round.

PITFALLS
 - Do not convert the scale to fp16 and multiply it into the weights: fp16 weight rounding is marginal against the sum|x*w|/1024 tolerance. Keep fp32 accumulation and fp32 scale.
 - Keep the 16 group accumulators: dropping them and folding the scale per weight costs ~20% and loses precision.
 - Nibble order and the low-nibble-first convention must match the reference exactly (verify one column against a scalar loop).
 - Do not read xs[buf] for a chunk that has not been synced; the buffer parity and the __syncthreads at the end of each iteration are load-bearing.
 - Keep m unused (assert-free); the shape is fixed at m=64, and rows are indexed by warp.
