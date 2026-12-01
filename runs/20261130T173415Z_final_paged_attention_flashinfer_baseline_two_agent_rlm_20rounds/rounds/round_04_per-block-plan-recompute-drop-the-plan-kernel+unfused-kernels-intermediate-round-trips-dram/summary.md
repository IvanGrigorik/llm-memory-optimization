Dropped the plan kernel: the decode plan (smallest chunk size C by binary search, per-sequence chunk
base offsets) is now recomputed inside every block by warp-synchronous helpers
(plan_pages/plan_count_chunks/plan_chunk_size) that use only __shfl_xor_sync — no shared scratch, no
barrier, no global plan state, no int scratch buffer/cudaMalloc. Both the main and the merge kernel
call the same helpers, so their chunk tables agree exactly. The main kernel's warp 0 then publishes
its own 4 scalars (batch, chunk_start, chunk_size, n_chunks) into 16 B of shared memory and the block
exits uniformly if bx >= n_chunks; smem grew 9232 -> 9248 B, so 8 blocks/SM are kept. The dense
block-table stride (b * max_pages_per_seq) replaces the deleted indptr array; params gained
max_pages_per_seq and lost chunk_seq/start/end/n_chunks_ptr. Host path is now exactly two launches.
Deviation from Finder: the plan is warp-local instead of a block-wide shared reduction (a block
reduction costs ~0.5 us/block on top of a ~60 ns warp plan; a block-wide barrier is still used to
publish the result). Kernel body, cp.async pipeline, layouts and math are round 3's, untouched.
