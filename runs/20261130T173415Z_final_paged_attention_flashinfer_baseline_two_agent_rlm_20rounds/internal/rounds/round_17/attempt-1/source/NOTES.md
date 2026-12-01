# paged_attention_flashinfer: FlashInfer decode attention as the starting kernel

- Source: https://github.com/flashinfer-ai/flashinfer (Apache-2.0), commit c15d50bcb39317db9d71ad658131693b67b24183,
  cloned to third_party/flashinfer.
- kernel.cuh is one file extracted from include/flashinfer/attention/decode.cuh (BatchDecodeWithPagedKVCache*),
  cascade.cuh (VariableLengthMergeStates), scheduler.cuh (decode plan), state.cuh, page.cuh, cp_async.cuh, math.cuh,
  vec_dtypes.cuh, fastdiv.cuh and utils.cuh. 81% of its code lines are identical to an upstream line; in the decode
  kernel body, 145 of 154.
- driver.cu is a byte-identical copy of benchmarks/memory/paged_attention/driver.cu.

## Deviations from upstream (marked [GLUE] in the file)

- The decode kernel is named paged_attention_kernel (the benchmark profiles by that name).
- Page table: the driver passes a dense block_table[batch][max_pages_per_seq] with -1 past the last page and the
  sequence lengths; upstream takes CSR indices/indptr and last_page_len. indptr[b] = b * max_pages_per_seq.
- Output is FP32 (the driver's type); K, V and q are FP16.
- The host-side plan (work estimation, splitting sequences into chunks) runs inside every launch, so it is inside
  the timed interval. It reads the sequence lengths back to the host each call. The workspace buffers a FlashInfer
  caller allocates once are held in a static object.
- std::max in device code is replaced by a local helper, because this benchmark does not build with
  --expt-relaxed-constexpr.

## Validation (RTX 6000 Ada, 2026-11-30)

- All six correctness cases and their six held-out seeds (seed + 100003): 0 wrong outputs.
- memopt baseline validation with sanitizer required: memcheck on all cases, racecheck and synccheck passed.
- Timed case (batch 64, seed 23), median of 20 launches: FlashInfer kernel 2.554 ms (2.550-2.558);
  the naive paged_attention baseline 10.07 ms (8.72-10.34).
