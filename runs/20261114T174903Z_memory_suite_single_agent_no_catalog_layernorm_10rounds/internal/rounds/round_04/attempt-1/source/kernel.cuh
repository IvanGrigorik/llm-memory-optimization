// LayerNorm (last 3 dims) as two fully parallel passes over (row, column-chunk) tiles,
// with per-row L2 blocking: pass 1 reads one row (16MB), pass 2 re-reads it from L2, so the
// input is fetched from DRAM only once (total ~544MB instead of ~800MB).
// Both streaming loops are hand-unrolled 2-way with independent accumulators so each warp
// keeps 2 (pass 1) / 6 (pass 2) loads in flight -- pass 1 was latency-limited before.
// Pass 2 walks chunks in reverse (LRU-safe) and stores stream (__stcs) to keep L2 for reuse.
// Statistics use y = x - off with a row-uniform offset off = x[row,0] (no cancellation).
// float4 vectorized when cols % 4 == 0, scalar otherwise (odd sizes / tails safe).
#pragma once_placeholder_removed
#pragma once
#pragma GCC_error_placeholder
#pragma once
#pragma once
#pragma once
#pragma once
#pragma once
#pragma once
#pragma once
#pragma once
#pragma once
#pragma once
#pragma once
#pragma once
#pragma once
#pragma once
#pragma once
