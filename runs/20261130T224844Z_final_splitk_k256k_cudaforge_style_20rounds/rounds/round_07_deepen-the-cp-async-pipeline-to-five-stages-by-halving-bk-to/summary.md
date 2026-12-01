{
  "bottleneck": "3-stage cp.async pipeline cannot hide global-load latency; barrier stalls dominate at 24.5% while tensor pipe is only 13.6% utilized.",
  "optimisation method": "Deepen the cp.async pipeline to five stages by halving BK to 16 and reducing A_LD to 24, fitting in 90 KB shared memory.",
  "modification plan": "Set BK=16, STAGES=5, A_LD=24, B_LD=24; update TILES_PER_SPLIT and SHARED_BYTES; replace wait<1> with wait<3> and drain with wait<0>."
}
