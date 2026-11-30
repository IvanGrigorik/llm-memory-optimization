Round 24 = round 23 plus an L2 prefetch stage 4 pairs ahead of the cp.async (Finder's only change).
Added l2_prefetch() (prefetch.global.L2, fire-and-forget, no commit/wait/fence) and, at the single
site right after the existing cp.async issues inside the `gp+1<npair` guard, threads 0..159 prefetch
pair gp+4's weights: pfc = tid/80 selects chunk 2(gp+4)+pfc, tile = min(bx*20 + (tid%80)/4, ntiles-1),
sector = (tid&3)*128, with the pointer rotating by 2*ntiles*512 per pair. Verified in Python that the
160 prefetches cover exactly the 20,480 B (last block: 16,384 B, clamped) that the staging code copies
3 pairs later, for every pair and both edge blocks. Everything else is round 23 verbatim: 640 threads,
grid 138, 32x160 tile, xs[3][32][264], 4x10,240 B weight stages, 1,280 B scale stage, DYN 92,928,
cp_wait<0>, one commit + one __syncthreads per pair, sub-batch macros, deq_pair, folds, epilogue, okW,
L2 window. No arithmetic, pipeline depth, stage count or wait level touched. Register cost ~+4.
