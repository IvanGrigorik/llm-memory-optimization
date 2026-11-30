Round 6 -> this round: only the packed B layout (prepare) plus 5 B-addressing lines / the post-slice block in w4a16_gemm_kernel. Stages, thread_k/thread_n, grid rule, scales, A path, reductions, write_result and mma/dequant untouched. Both config branches still select thread_k=128 / thread_n=128, so thread_n_blocks=thread_k_blocks=8 everywhere; the old (m,16,4,*) CALL_IF entries stay unreachable.

Repack (prepare_w4a16_weights, after `out` is built): rg=k/16, nblk=n/128, strip=rg*64 int4 = k*64 B;
for j<nblk: for r<rg: memcpy(dst4 + j*strip + (r/8)*512 + (r%8)*64, src4 + r*(n/2) + j*64, 64*sizeof(int4)); then cudaMemcpy out2 to packed_w (same nw*4 bytes). NOTE the one deviation from Finder's snippet: the strip base is j*(rg*64), not j*(rg*512) -- rg*512 int4 per strip would be 8x the buffer (and nblk*rg*512 = 4*nw); with rg*64 the buffer is exactly nw and equals the old size. Chunk granularity (64 int4 = 1024 B) and the (r/8)*512 + (r%8)*64 intra-strip order are exactly as instructed.

New B addressing (final text):
  int b_gl_rd_delta_o = b_sh_stride * thread_k_blocks; // one 128-k tile of the strip (== b_sh_stage)
  int b_gl_rd_delta_i = b_sh_stride * (threads / b_sh_stride); // == threads
  int b_gl_rd = b_sh_stride * (threadIdx.x / b_sh_stride) + (threadIdx.x % b_sh_stride);
  b_gl_rd += slice_col * (b_sh_stride * thread_k_blocks * k_tiles);
  b_gl_rd += b_gl_rd_delta_o * slice_row;
(b_gl_stride deleted; the constexpr b_sh_* block stays after these lines since it only uses template params.) Post-slice block:
  for (int i = 0; i < b_sh_wr_iters; i++) B_ptr[i] = B + b_gl_rd_delta_i * i + b_sh_stride*(threadIdx.x/b_sh_stride) + (threadIdx.x % b_sh_stride) + slice_col * (b_sh_stage * k_tiles);
(the old b_sh_stride - delta_o*k_tiles bump and the slice_col==0 fixup are gone). The prologue B_ptr loop and B_ptr[i] += b_gl_rd_delta_o in fetch_to_shared are unchanged.

Constants, identical for (1,8,8,8) and (4,8,8,8) since both use TN=TK=8, threads=256: b_sh_stride=64 int4 (1024 B), b_sh_stage=512 int4 (8192 B), b_sh_wr_iters=2, b_gl_rd_delta_o=512 int4 (8192 B), b_gl_rd_delta_i=256 int4 (4096 B), b_gl_rd=threadIdx.x. A block's 8 chunks per k-tile sit at 256i+64g = 0,64,...,448 and consecutive k-tiles are adjacent, so block j streams its contiguous j*k*64 .. (j+1)*k*64 bytes (256 KB at k=4096) sequentially; slice_col*k*4 int4 is the only per-strip offset. Verified by index simulation that the 512 int4 of each k-tile map linearly onto the shared tile (256i + 64g + tx%64 == b_sh_wr_delta*i + b_sh_wr), so shared memory layout, stage counts (6 for (1,8,8,*), 4 for (m,8,8,8)), smem sizes (75,264 / 99,328 B) and the one-launch path are unchanged. #include <cstring> added for memcpy.
