{
  "bottleneck": "Long-scoreboard 39% and barrier 25% stalls from shallow 2-stage cp.async pipeline; tensor pipe only 9.7% busy.",
  "optimisation method": "Deepen software pipeline to three cp.async stages with wait_group 1 and prefetch packed_w/scales two iterations ahead.",
  "modification plan": "Set STAGES=3; preload two A stages; each iteration issue stage it+2, use cp.async.wait_group 1 before syncthreads, and double-buffer next_packed/next_scale for it+2."
}
