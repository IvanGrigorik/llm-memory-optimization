Rewrote round 1 for DRAM read efficiency, following Finder.
Fixed DEFECT 1: B and A now load via `int4` (one LDG.E.128 per 16 B) instead of a struct of
__half2 that ptxas split into four 32-bit loads.
Fixed DEFECT 2: new decomposition BN=4096 columns/block, THREADS=512, VEC=8 (each thread
reads exactly one 16 B chunk of a k-row, so a k-row of the tile is one contiguous 8 KB run).
Cross-block split-K: grid dim3(7,32)=224 blocks, KC=256 consecutive k rows per block
(in-block k stride is plain N), __launch_bounds__(512,2) to keep 2 blocks/SM.
UNROLL=8 independent 16 B loads in flight; FP32 fmaf accumulation unchanged; A staged once
into 16 KB shared via int4 and broadcast-read.
Epilogue writes two float4 partials per thread into a `static` cudaMalloc'd buffer created
inside launch_gemm (no __device__ global); a 28x256-thread reduce_kernel sums 32 partials
deterministically into C on the same stream. All divisions exact, no tails.
Cost: +7.3 MB partial traffic + one tiny launch (~2% of runtime), traded for 4x fewer LSU
instructions and 8 KB DRAM runs.
