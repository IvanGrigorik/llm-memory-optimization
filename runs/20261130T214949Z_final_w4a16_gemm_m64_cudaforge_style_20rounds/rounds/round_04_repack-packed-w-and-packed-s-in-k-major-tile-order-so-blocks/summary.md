{
  "bottleneck": "Weight tiles are n-major, so concurrent blocks read 2 KB chunks with 128 KB stride, capping DRAM at 41% of peak.",
  "optimisation method": "Repack packed_w and packed_s in k-major tile order so blocks with the same k_iter stream contiguous weight/scale chunks.",
  "modification plan": "In repack_w4a16_w_kernel write dst=((size_t)k_tile*n_tiles+n_tile)*512+nl*8+wl; update w_base to (k_iter*n_tiles+n_tile)*512. Reorder packed_s to [group][n_tile][64] and update s_base."
}
