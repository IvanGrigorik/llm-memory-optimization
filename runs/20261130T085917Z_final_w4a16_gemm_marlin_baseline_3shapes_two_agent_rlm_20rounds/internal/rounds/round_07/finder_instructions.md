Base: round 6 (fastest). Only kernel.cuh changes. This round changes the PACKED LAYOUT OF B (prepare_w4a16_weights is allowed to store it in any order) plus the 5 B-addressing lines in the kernel. Do not touch anything else: no change to stages, thread_k/thread_n, the grid rule, the scale layout/fetch, the A path, the reductions, write_result, or the mma/dequant code.

WHY (measured, round 6): m1 = m16 = 0.04301 ms, m64 = 0.04710 ms. The ncu profile of this kernel at m1 reports a 29.79 us kernel reading 23.29 MB at 781.7 GB/s = 85.91% of the 910 GB/s ncu peak, and 22.54 MB of that is B. m16 matches m1 to the last digit, so the kernel is DRAM-bound and 96.8% of the traffic is B, which every block reads exactly once - the bytes cannot be reduced. The only remaining lever is DRAM efficiency (86% -> 90%+). Today block j reads, per 16-k row group, a 1024-byte chunk and jumps 88,064 bytes (n*8) to the next one: 256 chunks of 1 KB at an 88 KB stride. That defeats GDDR6 page locality. Make each block's B slice one contiguous, sequential 256 KB stream instead.

CHANGE 1 - prepare_w4a16_weights: add a final permutation of `out`.
`out` is the current Marlin-packed array, nw = n*k/8 uint32. Treat it as int4 units: nw4 = nw/4 int4. Its current index is
    old = r * (n/2) + j * 64 + o        // r = 16-k row-group in [0, k/16), j = 128-column strip in [0, n/128), o in [0, 64)
(that is: 1024 B per (r, j) chunk, 88,064 B between consecutive r for a fixed j).
Build a second vector and copy, with `rg = k/16`:
    std::vector<unsigned int> out2(nw);
    const int4* src = reinterpret_cast<const int4*>(out.data());
    int4* dst = reinterpret_cast<int4*>(out2.data());
    const int nblk = n / 128;
    for (int j = 0; j < nblk; ++j)
      for (int r = 0; r < rg; ++r)
        memcpy(dst + (std::size_t)j * (rg * 512) + (r / 8) * 512 + (r % 8) * 64,
               src + (std::size_t)r * (n / 2) + (std::size_t)j * 64,
               64 * sizeof(int4));            // 1024 bytes
    then cudaMemcpy out2 (not out) to packed_w, same size as before.
The constants 512 and 64 are not tunable: 64 int4 = 1024 B = 128 columns x 16 k, and 512 int4 = 8192 B = one 128-k tile for a 128-column strip (8 row-groups). The new layout is therefore
    new = j * (rg * 512) + t * 512 + ii * 64 + o     // t = r/8 (128-k tile), ii = r%8 (row-group inside the tile)
and block j owns the contiguous region [j * k * 64, (j+1) * k * 64) bytes = 262,144 B for k = 4096. nblk * k * 64 = n*k/2 bytes exactly, so the buffer size is unchanged.

CHANGE 2 - the five B-addressing lines in w4a16_gemm_kernel. Replace b_gl_stride (= prob_n/2, the inter-strip stride) by b_sh_stride (= thread_n_blocks*8, the per-strip chunk) in every B index:
    int b_gl_rd_delta_o = b_sh_stride * thread_k_blocks;   // was b_gl_stride * thread_k_blocks
    int b_gl_rd_delta_i = threads;                         // was b_gl_stride * (threads / b_sh_stride); equal to b_sh_stride*(threads/b_sh_stride) == threads
    int b_gl_rd = b_sh_stride * (threadIdx.x / b_sh_stride) + (threadIdx.x % b_sh_stride);
    b_gl_rd += slice_col * (b_sh_stride * thread_k_blocks * k_tiles);   // was b_sh_stride * slice_col
    b_gl_rd += b_gl_rd_delta_o * slice_row;                             // unchanged expression, new delta_o
b_sh_stride, b_sh_stage and b_sh_wr_iters are constexpr and declared after these lines - move the constexpr block above them, or write the expressions out. Keep `int b_gl_stride = 16 * prob_n / 32;` only if something still uses it; otherwise delete it (it must not appear in any B index).
Then make the post-slice pointer update a recomputation instead of an incremental bump: inside `if (slice_iters) { ... }` replace
    for (int i = 0; i < b_sh_wr_iters; i++) B_ptr[i] += b_sh_stride - b_gl_rd_delta_o * k_tiles;
    if (slice_col == 0) { for (int i = 0; i < b_sh_wr_iters; i++) B_ptr[i] -= b_gl_stride; }
with
    for (int i = 0; i < b_sh_wr_iters; i++)
      B_ptr[i] = B + b_gl_rd_delta_i * i + b_sh_stride * (threadIdx.x / b_sh_stride) + (threadIdx.x % b_sh_stride)
                   + slice_col * (b_sh_stride * thread_k_blocks * k_tiles);
(the prologue's B_ptr loop and `B_ptr[i] += b_gl_rd_delta_o` in fetch_to_shared stay as they are). B itself is never advanced by init_slice, so recomputing from B is correct.

CHECK THESE (I verified them for thread_n_blocks = 8, thread_k_blocks = 8, threads = 256):
- b_sh_stride = 32*8/4 = 64 int4 (1024 B), b_sh_stage = 64*8 = 512 int4 (8192 B), b_sh_wr_iters = 512/256 = 2 (unchanged, so the pipeline and shared layout are untouched).
- b_gl_rd = threadIdx.x for these parameters; delta_i = 256 int4 = 4096 B; delta_o = 512 int4 = 8192 B.
- The 8 chunks a block fetches per k-tile (i in 0..1, warp-group g in 0..3) sit at t*512 + 256i + 64g, i.e. 0,64,128,192,256,320,384,448 - one contiguous 8 KB run per k-tile, and consecutive k-tiles are adjacent, so each block streams 256 KB sequentially.
- Layout depends only on n and k, and every reachable instantiation uses thread_n_blocks = 8 / thread_k_blocks = 8 (round 6: both branches pick thread_k = 128, thread_n = 128). Keep it that way: the (m,16,4,*) CALL_IF entries are incompatible with this layout - leave them in the list only if they stay unreachable, and state in your summary that both config branches still select 128/128.

KEEP UNCHANGED: the literal kernel name, both interfaces, the scale layout and s_gl_rd/s_sh_rd, the A path, stages (6 for (1,8,8,*), 4 for (m,8,8,8)), the 99,328 B / 75,264 B smem sizes, the grid rule blocks = min(prob_n/thread_n, sms), the patch-barrier lines, the reductions, and the one-cudaLaunchKernel-per-call launch path.

PITFALLS
- The 1024-byte copy unit is 64 int4, and `o` in the old index runs over int4, not uint32. Mixing the two silently transposes the weights and produces wrong-but-finite results.
- rg*512*4 uint32 per strip must equal k*64 bytes; assert this by construction (rg = k/16), not by a runtime check.
- Do not reorder A or the scales; only B changes.
- prepare_w4a16_weights must still depend only on qweight, scales, n and k and must leave its inputs unchanged; it may use host memory freely.
- You cannot compile or profile. In your summary, paste the final text of the five B-addressing lines, the new post-slice block, and the repack loop, and state b_gl_rd_delta_o / b_gl_rd_delta_i / b_sh_stride / b_sh_stage / b_sh_wr_iters for (1,8,8,8) and (4,8,8,8).