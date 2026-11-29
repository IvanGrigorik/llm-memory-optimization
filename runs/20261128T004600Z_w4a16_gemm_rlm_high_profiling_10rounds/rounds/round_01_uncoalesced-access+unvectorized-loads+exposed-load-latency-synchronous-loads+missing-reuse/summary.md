Rewrote round 0 with all four selected strategies in one design.

Uncoalesced access: prepare_w4a16_weights now repacks qweight to [kTile=128][word][column] and scales to [kTile][column], so threadIdx.x always walks the contiguous column dimension (8 B uint2 / 16 B uint4 per thread, consecutive columns).

Unvectorized loads: weights 8-16 B/thread via uint2/uint4, x 16 B via uint4, y 4 B (half2) stores; a nibble is turned into (nibble-8) with one PRMT into the mantissa of 2^23 plus one FSUB (no branch, no int cvt).

Exposed latency: the next packed word is prefetched with absolute indices (no out-of-range read) one iteration ahead, and the g-loop is not unrolled, so the weight load is in flight during the FMAs.

Missing reuse: register blocking TC columns x RP rows dequantizes a word once for RP rows and converts x once for TC columns; each block covers all m rows, so the weight tile is fetched once per column block and the shared x tile comes from L1/L2.

Per-m configs (TC,RP,NROWG,KSPLIT,NCOLG): m=1 (4,1,1,16,8) 128 thr, 32 cols; m<=16 (2,4,4,8,16) 512 thr, 32x16; else (2,8,4,2,32) 256 thr, 64x32. k-slice partials reduced once in shared memory (<=3.6 KB).
