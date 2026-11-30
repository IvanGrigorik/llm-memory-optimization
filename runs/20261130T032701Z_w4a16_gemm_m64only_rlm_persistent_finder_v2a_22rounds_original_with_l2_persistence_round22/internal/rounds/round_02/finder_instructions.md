
GOAL: move the inner loop from fp32 FFMA to tensor cores (mma.m16n8k16). Round 1 measures 215.7 us / 508k cycles with Compute(SM) 44.5 %, FMA pipe 37.6 % of a *measured* peak of 128 FFMA/clk/SM, 3.94 warps/SM, DRAM only 12 % (23.8 MB read = 26 us of DRAM). 90.2M of the 127.9M instructions are the unavoidable FFMA, so the fp32 path cannot go below ~64 us. The same MACs need only 1.41M mma instructions, so the tensor pipe and the 26 us DRAM floor become the limits. Keep both interfaces, the literal `w4a16_gemm_kernel` name, the scale layout `packed_s[gg*n + c]`, the exact fp32 per-128-k scale fold, `n` read at run time, `m` unused.

## 1. prepare_w4a16_weights: new packed_w layout (must change together with the kernel)

G16 = k/16 = 256, NW = k/8. Store `packed_w[(g16*n + c)*2 + p]`, p in {0,1}. Word (g16,c,0) holds the nibbles of k = 16*g16 + 0..7, word p=1 holds k = 16*g16 + 8..15. Inside a word the nibble of local index t (0..7) goes to
  bits 4*(t/2)     if t is even
  bits 16 + 4*(t/2) if t is odd
i.e. k+0 -> bits 0-3, k+1 -> 16-19, k+2 -> 4-7, k+3 -> 20-23, k+4 -> 8-11, k+5 -> 24-27, k+6 -> 12-15, k+7 -> 28-31.
Why: `lop3.b32 %0,%1,0x000F000F,0x64006400,0xEA` returns half2(1024+nib(bits 0-3), 1024+nib(bits 16-19)), so `SPREAD(W >> 4*m) - 1032` (sub.f16x2 with __float2half2_rn(1032.f)) yields exactly half2(w[2m], w[2m+1]) - the consecutive-k pair the mma B fragment needs, in one instruction. That pairing is load-bearing; the round-1 layout is incompatible.
Repack kernel: one thread per (g16, c): read `qweight[c*NW + 2*g16]` and `+1` (source nibble of kk is `(word >> 4*(kk%8)) & 15`), write the two output words at `packed_w + (size_t)(g16*n + c)*2` (8 B per thread, coalesced). Keep the scale repack exactly as in round 1.

## 2. Main kernel

Launch: `grid(ceil(n/160), 2)`, block = 320 threads (10 warps) => 138 blocks on 142 SMs, one block per SM, 10 warps/SM. Block covers rows [32*blockIdx.y, +32) and columns [160*blockIdx.x, +160). Warp `w = threadIdx.x/32` covers `colBase = blockIdx.x*160 + 16*w` .. +15 = 2 n-tiles of 8 columns; the whole block shares the same 32 x-rows.

Per lane: `gr = lane>>2` (0..7), `m = lane&3`. Per warp: 2 m-tiles (rows 16*mt, mt=0,1) x 2 n-tiles. Registers: `float acc[2][2][4]` and `float gacc[2][2][4]` (32 total), `uint32 a[2][4]`, `uint32 b[2][2]`.

Weight load + dequant, per k-step g16, per n-tile nt (column c = colBase + 8*nt + gr):
  `uint2 q = *(const uint2*)&packed_w[(size_t)(g16*n + c)*2];`   // 8 B per lane, 4-lane broadcast, 64 B per warp
  `b[nt][0] = SPREAD(q.x >> (4*m)) - 1032;  b[nt][1] = SPREAD(q.y >> (4*m)) - 1032;`

A fragments: x is fp16 in shared as `__shared__ __half xs[2][32][136]` (row stride 136 halves = 272 B; 272 mod 128 = 16 keeps both ldmatrix and 4-B reads conflict-free). Per m-tile:
  `ldmatrix.sync.aligned.m8n8.x4.shared.b16 {a[mt][0..3]}, [&xs[buf][16*mt + 8*((lane>>3)&1) + (lane&7)][k0 + 8*(lane>>4)]];`
with `k0` = 16 * (k-step index inside the chunk). Result: a0 = A[gr][2m..2m+1], a1 = A[gr+8][2m..], a2 = A[gr][2m+8..], a3 = A[gr+8][2m+8..]. (Equivalent fallback if ldmatrix misbehaves: four `*(const uint*)(&xs[buf][16*mt + gr(+8)][k0 + 2m(+8)])` loads, also conflict-free.)

mma, per (mt, nt): `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {g0,g1,g2,g3}, {a[mt][0..3]}, {b[nt][0],b[nt][1]}, {g0,g1,g2,g3}` with g = gacc[mt][nt] and `"+f"` constraints. Fragment meaning: c0 = C[gr][2m], c1 = C[gr][2m+1], c2 = C[gr+8][2m], c3 = C[gr+8][2m+1] (rows inside the 16-row m-tile, columns inside the 8-column n-tile).

Pipeline: chunk = 128 k = exactly one scale group, 32 chunks, 8 k-steps each, double buffered:
```
issue cp.async for chunk 0; commit_group;
for (gg = 0; gg < 32; ++gg) {
  if (gg+1 < 32) { for (i = tid; i < 512; i += 320)   // 32 rows x 16 x 16 B
        cp.async.cg.shared.global [&xs[(gg+1)&1][i>>4][(i&15)*8]],
                                  [x + (row0 + (i>>4))*k + (gg+1)*128 + (i&15)*8], 16;
      cp.async.commit_group; }
  __half2 s[2]; s[nt] = *(const __half2*)&packed_s[(size_t)gg*n + colBase + 8*nt + 2*m];
  for (t = 0; t < 8; ++t) { g16 = gg*8 + t; ... 2 x (uint2 load + 2 SPREAD + 2 sub) + 2 ldmatrix + 4 mma ... }
  cp.async.wait_group 1; __syncthreads();
  for (mt, nt) { acc[..][0] += s[nt].x*gacc[..][0]; acc[..][1] += s[nt].y*gacc[..][1];
                 acc[..][2] += s[nt].x*gacc[..][2]; acc[..][3] += s[nt].y*gacc[..][3]; zero gacc; }
}
```
16 fmaf + 16 zeroes per 128 k, i.e. one instruction per mma - cheap and keeps the scale exact in fp32.

Epilogue: `*(__half2*)&y[(row0 + 16*mt + gr)*n + colBase + 8*nt + 2*m] = __floats2half2_rn(acc[0], acc[1]);` and the same at row +8 for acc[2], acc[3].

Predication: n = 11008 = 68*160 + 128, so in the last column block warps 8 and 9 are entirely out of range: use `bool okW = (colBase < n)` to predicate the weight loads (use a zero uint2) and the stores, but every warp must still execute the cp.async loop and `__syncthreads()` - never return early or skip a barrier.

Budget check: per SM 20.9M MACs = 41k tensor cycles (~17 us at 512 MAC/clk/SM, ~35 us at 256), L2 traffic 36 MB (x) + 43 MB (weights, both row halves) = 79 MB at the measured 6.2 TB/s, DRAM 21.5 MB = 26 us. Expect 30-45 us (5-7x). Keep `__launch_bounds__(320)`.

PITFALLS
- Prepare and kernel must switch layouts together; a mismatched pair silently gives wrong results. Hand-trace lane 0 and lane 5 before submitting: lane 5 (gr=1, m=1) must end up with b0 = w[colBase+1][k0+2..3] and c0 = y[row0+1][colBase+2].
- Never multiply the fp16 weights by the scale (round 1 got this right); the scale stays fp32 and per 128-k group.
- Zero gacc and acc before the k loop; use "+f" on all four accumulator operands.
- cp.async needs 16-B alignment: x base + (row*k + chunk*128 + j*8) halves is always 16-B aligned, and 136 halves per row keeps it so.
- Do not let the shared-buffer parity and the per-chunk wait_group/syncthreads get out of sync: the buffer written by the cp.async of chunk gg+1 is the one last read at gg-1.
- Keep the literal kernel name `w4a16_gemm_kernel`; keep both interface signatures; `m` stays unused.
