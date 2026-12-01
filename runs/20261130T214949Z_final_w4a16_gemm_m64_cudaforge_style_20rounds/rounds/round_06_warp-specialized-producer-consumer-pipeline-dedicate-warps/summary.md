{
  "bottleneck": "Barrier stalls (20.9%) from per-k-iteration __syncthreads serializing int4→fp16 weight unpacking with WMMA, leaving the tensor pipe at only 7.9%.",
  "optimisation method": "Warp-specialized producer/consumer pipeline: dedicate warps to int4→fp16 scale-unpacking into a multi-stage shared-memory ring buffer using mbarriers, so WMMA warps run without full-block barriers.",
  "modification plan": "Split the 8 warps into 2 unpack-producer and 6 mma-consumer warps; replace per-iteration __syncthreads with mbarrier arrive/wait over a 4-deep Bs stage ring; keep cp.async double-buffering for As."
}
