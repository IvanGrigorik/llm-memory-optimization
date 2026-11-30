Round 10 could not be completed: both attempts that changed the k-sum's structure were rejected by the checker.

Attempt 1 (k split in two, 276 blocks, half2-atomic combine) failed with 703,877 wrong outputs: any cross-block combine of the two k-halves must pass the partial sums through FP16, which rounds twice.

Attempt 2 (the geometry change Finder's profile actually asks for: 640 threads / 20 warps, one block per SM, warp = 32 rows x 8 columns, everything else copied verbatim from round 9 - same deq_pair, same ga/gb split, same fp32 per-128-k fold, same stage schedule) failed with exactly two outputs one ulp off (-6.99609375 vs -7, 39.03125 vs 39), i.e. a rounding-level difference, not a structural one. Since round 9's kernel passes the same check, this submission reverts to round 9's kernel verbatim (104.563x) rather than risk a third failure.

Recommendation for Finder: the remaining headroom must be taken without touching the per-output FP32 accumulation order (no split-k, no FP16 combines, no change to the 128-k fold), and any geometry change must be validated in small steps; the 20-warp variant needs a fresh look at why two outputs shift by one ulp.
