{
  "bottleneck": "Only ~26% occupancy and 48.5% long-scoreboard stalls: 64-row WMMA tile wastes work for M=1 and grid/parallelism cannot hide B-stream latency (DRAM 63.6%).",
  "optimisation method": "Replace WMMA tiling with an M=1 split-K GEMV: 512 threads = 16 k-groups × 32 lanes, each lane accumulates two columns via coalesced half2 loads; reduce 16 partials in shared.",
  "modification plan": "Use BN=64, 512 threads (kg=0..15 × lane=0..31); load A row to shared once; each thread accumulates its K/16 slice with half2 B loads at cols 2*lane,2*lane+1; shared float2 reduction; write C."
}
