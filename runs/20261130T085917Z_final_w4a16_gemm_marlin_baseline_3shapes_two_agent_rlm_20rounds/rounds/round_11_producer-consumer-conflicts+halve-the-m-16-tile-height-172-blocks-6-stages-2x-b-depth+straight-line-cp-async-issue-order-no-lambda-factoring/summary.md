Round 10 -> this round, only kernel.cuh, big-m path only.

New first branch in marlin_cuda: if (prob_m > 32 && prob_m % 32 == 0 && thread_n_blocks == 8 && thread_k_blocks == 8 && group_blocks == 8) { par_m = prob_m/32; thread_m_blocks = 2; blocks = (prob_n/thread_n)*par_m; CALL_IF(2,8,8,8,STAGES_M2,SMEM_K128_M2); return 0; } -- prob_m passed unchanged. (64,11008,4096): blocks 172, kernel parallel 2, prob_m 32, iters 32 = k_tiles; simulated all 172 bids -> slice_row 0, slice_col_par = bid, slice_count 1, no dead block. (64,2048,4096): blocks 32, iters 32, same. prob_m 33 and <= 32 never enter.

STAGES_M2 = 6 for (2,8,8,8): stage 16,640 B, total 99,840 B, 1 block/SM, 2 B groups in flight. fetch_to_shared: lambdas removed, both orders written out in full, b_first unchanged.

Deviation: the branch also needs group_blocks == 8, as (2,8,8,8) is valid only when group_blocks/thread_k_blocks == 1; other group sizes fall through to the untouched loop. set_smem_attr caches only cudaSuccess.

Unchanged: prob_m <= 16 ((1,8,8,*) 6 stages/75,264 B, grid rule), (3,8,8,8), (4,8,8,8), m=33 path, repack, addressing, scales, reductions, interfaces, no __launch_bounds__.
