{
  "bottleneck": "Two full-block __syncthreads per BK iteration with only one resident block cause 20.8% barrier stalls and limit tensor-pipe issue.",
  "optimisation method": "Use a single-barrier cp.async software pipeline: issue the next tile's async load after WMMA compute, wait for the current stage, then one __syncthreads.",
  "modification plan": "Move load_stage/commit for tile i+2 below the WMMA loop; replace top wait with cp.async.wait_group<1>; keep only the pre-compute __syncthreads and delete the trailing one."
}
