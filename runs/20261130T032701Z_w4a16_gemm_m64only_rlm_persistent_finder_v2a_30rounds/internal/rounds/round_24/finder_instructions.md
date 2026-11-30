
GOAL: stop the DRAM from idling by adding an L2 prefetch stage in front of the existing cp.async. Base = round 23 (the fastest kernel). Round 23 profiles at 31.68 us / 79,690 cycles with DRAM throughput 82.4 % (22.68 MB read = exactly the compulsory weight stream), L1 46.8 %, ALU 32.8 %, tensor 28 %, IPC 1.55, 20 warps. The pair period is 4,981 cycles and the DRAM only needs ~3,700 of them to deliver that pair's 10.3 KB, so the memory pipe is idle ~18 % of the time; 32 % of all warp-stall samples sit on the two statements at the top of the pair body (`cp_wait<0>` and the barrier), i.e. warps wait for the cp.async group whose copies were issued exactly one pair earlier. With a ~2.1 B/cycle/SM DRAM allowance and a 10.3 KB/pair demand, one pair of slack is only just enough, so any jitter stalls the whole block. Fix: keep the cp.async one pair ahead but make it hit L2 by prefetching the same bytes into L2 four pairs earlier. The whole weight stream is 22.5 MB and the L2 is 96 MB, so the prefetched lines survive; a prefetch is a hint and cannot change results.

## The change: a `prefetch.global.L2` stage, 4 pairs ahead

1. Add a helper next to `cp_async16`:
```
__device__ __forceinline__ void l2_prefetch(const void* p) {
    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
}
```
2. In the pair loop, right after the existing `cp.async` issues (same place, so the barrier structure is untouched), prefetch the weights of pair `p + 4`:
```
// 2 chunks x 20 tiles x 512 B = 20,480 B = 160 sectors of 128 B -> threads 0..159
if (tid < 160) {
    const int pf = 4;                                   // pairs of lead time
    if (gp + pf < npair) {
        const int c   = 2 * (gp + pf) + (tid >> 7);     // chunk 2(p+4) or 2(p+4)+1 (tid 0..127 / 128..159? see below)
        const int ti  = min(blockIdx.x * 20 + ((tid >> 4) & 15), ntiles - 1);
        const int off = (tid & 15) * 128;               // 512 B per tile = 4 sectors
        l2_prefetch(reinterpret_cast<const char*>(packed_w)
                    + ((std::size_t)c * ntiles + ti) * 512 + off);
    }
}
```
Choose the mapping so that exactly 160 prefetches cover 2 chunks x 20 tiles x 4 sectors: `tid < 160`; `s = tid` → `chunk_sel = tid / 80` (0 or 1), `rem = tid % 80`, `tile_in_block = rem / 4` (0..19), `sector = rem % 4`. Then
```
const int c   = 2 * (gp + pf) + (tid / 80);
const int ti  = min(blockIdx.x * 20 + ((tid % 80) / 4), ntiles - 1);
const int off = (tid % 4) * 128;
```
3. Do not change anything else: the `cp.async` issues stay one pair ahead, `cp_commit()` stays exactly once per pair at the same place, `cp_wait<0>()` and the single `__syncthreads()` stay at the top of the pair, and the number of pending groups is unchanged. The prefetch instructions are fire-and-forget: they need no wait, no commit and no fence.

## MUST STAY BIT-IDENTICAL (round 23 verbatim)
640 threads / 20 warps (2 row groups x 10 column groups), `grid(ceil(n/160), 2)` = 138 blocks, 32 rows x 160 columns per block, 16 rows x 16 columns per warp, `xs[3][32][264]`, the 4 x 10,240 B block-shared weight stages, the 1,280 B shared scale stage added in round 23 (DYN = 92,928, `cudaFuncSetAttribute` kept), the 20-slot weight staging (one `cp.async` per thread, slot = warp, tile clamped), the 2 x `cp.async` per staging thread for x, the 40-thread scale staging, the sub-batch macros (LDS.128 / dequant / ldm_x4 / mma order), `deq_pair`, the `fmaf(sx, ga+gb, acc)` folds and their positions, the scale `LDS` read, the epilogue, `okW = (colBase + 16 <= n)` with the safe-column redirect, every warp executing every `cp_commit`/`cp_wait`/`__syncthreads()`, no early return, the literal kernel name `w4a16_gemm_kernel`, both interface signatures, `m` unused, and the host-side L2-window code. Do not change any arithmetic, the pipeline depth, the stage counts, the commit groups or the wait level (rounds 17 and 19 each lost ~4 us doing that).

## Verify and report
`dram__bytes_read.sum` unchanged ~22.7 MB (prefetches do not add DRAM traffic, they only reorder it); DRAM throughput >= 90 %; the `cp_wait`/barrier stall samples at the top of the pair body should drop well below 32 % of the total; `Elapsed Cycles` <= 74,000 (from 79,690); instructions per SM-chunk <= 3,650 (160 extra prefetch instructions per pair is ~5 per SM-chunk); `registers_per_thread` <= 102 with zero spills; `LDSM` 160, `HMMA` 320, `LDS.128` 160 per SM-chunk unchanged. Target 29.5-30.5 us.

## PITFALLS
- A prefetch must never fault or be waited on. Clamp the tile index with `min(...)` exactly like the staging code, and keep the prefetch inside an `if (gp + 4 < npair)` guard so the last pairs do not touch data past the buffer.
- Do not move the prefetch before the barrier or into the sub-batch macros: it must stay a uniform, single-site statement next to the copies.
- The 160 prefetches must cover all 160 sectors of the two chunks; a wrong `tid / 80` split silently prefetches half the data and gains nothing (this is the most likely mistake - hand-check the mapping for tid = 0, 79, 80, 159).
- If DRAM throughput does not rise, report it and stop: do not add a deeper ring or a second prefetch distance in the same round.
- Keep the prefetch distance at exactly 4 pairs (~20,000 cycles of lead): shorter does not cover DRAM latency plus queueing, longer risks eviction by the other blocks' streams.
