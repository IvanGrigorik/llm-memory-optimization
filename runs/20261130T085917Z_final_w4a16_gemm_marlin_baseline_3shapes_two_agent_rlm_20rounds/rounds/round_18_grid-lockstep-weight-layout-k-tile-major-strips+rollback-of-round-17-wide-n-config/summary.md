Round 16 kernel verbatim except the packed-B inter-strip ordering (layout-only experiment).

prepare_w4a16_weights final repack loop is now r-outer / j-inner with dst
  memcpy(dst4 + (r/8)*(nblk*512) + j*512 + (r%8)*64, src4 + r*(n/2) + j*64, 64*sizeof(int4));
size unchanged (nw*4 B), inputs untouched.

Three kernel lines changed:
  int b_gl_rd_delta_o = n_tiles * (b_sh_stride * thread_k_blocks);
  b_gl_rd += slice_col * (b_sh_stride * thread_k_blocks);
  B_ptr[i] = B + b_gl_rd_delta_i*i + b_sh_stride*(threadIdx.x/b_sh_stride) + (threadIdx.x % b_sh_stride) + slice_col * b_sh_stage;
(plus the 3 comment lines describing the layout).

Numbers: b_sh_stride=64, thread_k_blocks=8 -> b_sh_stride*thread_k_blocks = 512 int4. n_tiles = prob_n/16/8 = n/128 = 86 for the timed shapes, so b_gl_rd_delta_o = 86*512 = 44032 int4 = 688 KB for BOTH (1,8,8,8) and (4,8,8,8) (thread_n_blocks = 8 in every reachable instantiation).

Verified in Python (no GPU): the map (r,j,o)->slot is a bijection over nw/4 int4 for (256,256),(512,128),(512,256),(768,1024),(256,4096), and the set the kernel reads for (block j, k tile t, s in [0,512)) holds exactly source chunk (r = 8t + s/64, j, o = s%64) - identical content to round 16 at every kernel address, only the global ordering changed.

Unchanged (diff-verified): stages (3 small / 4 K128), thread_k=thread_n=128, grid rule, scales, A path, reductions, interfaces, kernel name, one launch, no __launch_bounds__, no L2::256B.
