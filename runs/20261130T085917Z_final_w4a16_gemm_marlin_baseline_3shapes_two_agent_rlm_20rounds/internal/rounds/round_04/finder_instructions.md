Base: round 1 (fastest correct round). Only kernel.cuh changes. This round changes the HOST launch path only. Do not touch the device code: the kernel body, the template argument lists, the stage counts, the grid sizing (`blocks = min(prob_n/thread_n, sms)` for prob_m <= 16), the scale fetching, the reductions and prepare_w4a16_weights' packing must stay byte-identical to round 1. Rounds 2 and 3 lost time on m64 by editing the inner loop; we are not going there again this round.

DIAGNOSIS - the fixed per-call cost, not the kernel, is now the biggest term.
Round 1 per-case times: m1 = 0.04294 ms, m16 = 0.04301 ms, m64 = 0.0512 ms. The ncu profile of the same kernel at m1 reports a kernel duration of 29.79 us with 781.7 GB/s of DRAM traffic (23.29 MB), i.e. 86% of the achievable peak. m1, m16 and m64 all read the same ~23.3 MB of packed weights, so their kernels are all near ~30 us, yet the harness reports 43 us / 43 us / 51 us. The consistent explanation is ~13 us of fixed cost per timed call that is NOT kernel execution: everything the host does between the harness' start event and the kernel actually starting, plus the launch API itself. Evidence that this host time is inside the timed window: round 1's only launch-path change (hoisting cudaFuncSetAttribute out of the per-call path) moved m16 from 0.04413 to 0.04301 ms, a 1.1 us gain, while removing an entire cross-block reduction chain from the m1 kernel gained only 0.15%.

CHANGE - delete every per-call host API call; do all one-time setup in prepare_w4a16_weights.
Today `launch_w4a16_gemm` performs, on every timed call:
  1. `marlin_ref::ok(cudaGetDevice(&dev))`
  2. four `marlin_ref::env_int(...)` calls, each a `std::getenv` string scan
  3. inside `marlin_cuda`: `if (sms == -1) cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);`
  4. inside CALL_IF: `cudaFuncSetAttribute(...)` (already guarded by a static bool since round 1)
Do this instead:
- Add a small file-scope struct with function-local statics, e.g.
      struct launch_cfg { int dev; int sms; };
      inline launch_cfg& cfg() { static launch_cfg c = {-1, -1}; return c; }
  and in `prepare_w4a16_weights` (which runs once per process, untimed, and already calls cudaMemcpy/cudaMalloc) fill it: `cudaGetDevice(&cfg().dev);` and `cudaDeviceGetAttribute(&cfg().sms, cudaDevAttrMultiProcessorCount, cfg().dev);`. Also perform the `cudaFuncSetAttribute(..., cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM)` for EVERY instantiation that the CALL_IF list can reach, there, once. `prepare_w4a16_weights` may take any n/k arguments - use a fixed list of the instantiations (the same ones CALL_IF declares), not n/k-dependent logic.
- `launch_w4a16_gemm` then becomes: no cudaGetDevice, no getenv, no attribute call. Pass `cfg().dev` and `cfg().sms` and the constants `thread_k = -1, thread_n = -1, max_par = 16` to `marlin_cuda`. Keep `if (err) throw ...` (error path only).
- Inside `marlin_cuda`, remove the `if (sms == -1) cudaDeviceGetAttribute(...)` fallback (or keep it but only as the branch that is never taken because sms is now always >= 1); the SM count must come from the cached value. Keep the `thread_k == -1 || thread_n == -1` config selection: it is pure integer arithmetic on prob_m and must stay (it decides thread_k/thread_n per call).
- Keep the static-bool guard inside CALL_IF as a safety net in case an instantiation is reached that prepare did not set, but it must be false on every timed call.
- Also remove the now-unused `marlin_ref::env_int` helper if nothing else uses it (do not remove `perms`, `workspace`, or `ok`).

WHY THIS IS LEGAL AND REAL: the cached values are device attributes and compile-time instantiation attributes. Nothing derived from x, m, n, k or from a previous call's data is cached, no result is reused, no kernel is skipped, all work stays on `stream`, and the same code would be faster in production where such a launch is issued repeatedly. `prepare_w4a16_weights`' output still depends only on qweight, scales, n and k.

PITFALLS
- Do not add cudaDeviceSynchronize, cudaStreamSynchronize, cudaPeekAtLastError or any stream/event query to the launch path - that would add cost, not remove it.
- Do not cache anything per-shape. `prob_m/prob_n/prob_k` handling, `iters`, the stripe math and the `parallel` loop stay computed per call.
- Keep the literal kernel name `w4a16_gemm_kernel` and both function signatures exactly as they are.
- The `sms` value must still be 142 on this device so that m64 keeps `blocks = sms` and m1/m16 keep `blocks = min(prob_n/thread_n, sms)`. If prepare's device query ever failed, fall back to 142? No - fall back to `cudaDeviceGetAttribute` once inside prepare, never in the launch.
- You cannot compile or profile. In your summary, list the complete set of CUDA runtime calls that remain in `launch_w4a16_gemm` and in `marlin_cuda` per timed call (I expect: exactly one `cudaLaunchKernel`), and confirm the device code is unchanged from round 1.