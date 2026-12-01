{
  "bottleneck": "Long-scoreboard stalls (43.8%) dominate: packed_w/scales LDGs are consumed immediately each K-iteration, with only 39.8% occupancy to hide latency.",
  "optimisation method": "Software-pipeline the packed-weight and scale loads in registers, prefetching the next K-iteration's B operands while current MMAs execute.",
  "modification plan": "Add two raw-B register buffers; preload k_iter_start before the loop; each iteration issue next packed_w/scale loads, dequantize the current buffer, then swap."
}
