{
  "bottleneck": "2-stage cp.async pipeline causes 20.5% barrier stalls and limits tensor-pipe utilization to 15.6%.",
  "optimisation method": "Deepen the cp.async pipeline to 4 stages using available shared memory, with wait_group<2> and rotating stage indices.",
  "modification plan": "Set STAGES=4; preload 3 tiles; in the loop use cp_async_wait<2>, sync, issue load i+3 into stage (i+3)&3, then compute stage i&3."
}
