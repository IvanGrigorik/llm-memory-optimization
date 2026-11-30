
Build on **round 18** (correct, 3.009 ms, **0 local-memory bytes**, tensor pipe 68.9 % — the healthiest kernel; it is only 1.6 % behind the best-ever 2.961 ms and it is the only fast kernel with no spills). Change **only the fragment schedule inside `compute_stage`**, keeping the register count and the instruction count identical. Do not touch the copies, the loop, the bases or any constant.

## 1. The measured problem in round 18
Warp stalls per issued instruction: `math_pipe_throttle` 18.06 (healthy, pipe busy), then **`short_scoreboard` 3.33**, `wait` 2.97, `long_scoreboard` 2.68, `mio_throttle` 2.67, `barrier` 1.68 — total 31.4 cycles. `sm__pipe_tensor_cycles_active` is 68.9 %, so the tensor pipe is idle ~31 % of cycles, and the largest non-pipe stall is `short_scoreboard`, i.e. an `ldmatrix` whose result is consumed one instruction later. The A fragment is the culprit: it is loaded at the top of each kk step and used by the very next `mma`, while B already gets one step of distance because `bf[j]` is refilled after its last use.

## 2. The new schedule: double-buffer A, recycle B in two column passes (same 88 registers)
`a[2]` (16 regs) + `bf[2]` (8 regs) + `acc[2][4]` (64 regs) = **88 fragment registers, exactly what round 18 uses now**, so ptxas must stay at 128 registers with 0 spills. LDSM per kk step stays 6 (2 A + 4 B) and MMA stays 8:
```cpp
// before the kk loop: preload A for kk = 0
wmma::load_matrix_sync(a[0], sa + 0,                      16);   // rows wm*32 + 0..15
wmma::load_matrix_sync(a[1], sa + 256,                    16);   // rows wm*32 + 16..31

#pragma unroll
for (int kk = 0; kk < BK; kk += 16) {                       // 4 steps, kk is an immediate
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {                  // columns wn*64 + pass*32 + {0,16}
        wmma::load_matrix_sync(bf[0], sb + kk*LDB + pass*32,      LDB);
        wmma::load_matrix_sync(bf[1], sb + kk*LDB + pass*32 + 16, LDB);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::mma_sync(acc[0][pass*2 + j], a[0], bf[j], acc[0][pass*2 + j]);
            wmma::mma_sync(acc[1][pass*2 + j], a[1], bf[j], acc[1][pass*2 + j]);
        }
        // prefetch A for the next kk step: 4 mma of distance before it is consumed
        if (pass == 0 && kk + 16 < BK) {                    // compile-time under the unroll
            wmma::load_matrix_sync(a[0], sa + (kk>>4)*A_CHUNK_H + A_CHUNK_H,       16);
            wmma::load_matrix_sync(a[1], sa + (kk>>4)*A_CHUNK_H + A_CHUNK_H + 256, 16);
        }
    }
}
```
`acc[i][j]` maps to the same output columns as today (`j` is the 16-column group index 0..3, i.e. `acc[i][2*pass + j]`), so the epilogue is unchanged. All addresses stay `base + compile-time immediate` off the two generic bases `sa`/`sb`; no new pointer variables, no hand-written PTX.

## 3. Everything else stays byte-for-byte from round 18
Tile 128x256, BK=64, STAGES=2 load-before-compute, chunk-major A (`ldm=16`), padded B (`LDB=264`), 512 threads, `wm=warp>>2/wn=warp&3`, split-K=4 grid (4,8,4), the by-value copy state with `asa`/`bsa` for `cp16o` and `aw`/`bw` for the `wmma` loads, the six `cp16o<imm>` copies per stage, the rolled loop with the select-clamped tile pointers and unconditional `Ap += BK; Bp += BKN;`, the shared-memory split-K epilogue with `atomicAdd`, the launcher memset, `cudaFuncSetAttribute(100352)`, `__launch_bounds__(512)`.

## 4. Gates before submitting (report each number)
- `Registers Per Thread` <= 128 and **`Local Memory Spilling Requests = 0`** (round 18 has both; this change must not regress them).
- `smsp__inst_executed` within 5 M of round 18's **322.8 M** — the change is register- and instruction-neutral by construction.
- `short_scoreboard` per issued instruction <= 2.5 (round 18: 3.33) and `sm__pipe_tensor_cycles_active` >= 70 %.
- Correctness: 1024 k-tiles per block, tile `kt` from stage `kt&1`, 128 blocks, every C element written by exactly 4 blocks, memset kept, no tails. Verify that `acc[i][2*pass + j]` still lands on output columns `wn*64 + pass*32 + j*16` (this is the only place a mistake can hide).

## 5. If it does not fit the register budget
Drop the A prefetch to only `a[0]` (keep `a[1]` loaded in place) and say so; do not exceed 128 registers and do not introduce spills.

## 6. Pitfalls
- Do not change the copies, the unit mappings, LDB, the A layout, BK, STAGES, threads, the warp tile or split-K: rounds 8, 9, 12, 14, 16 each lost 20-85 % there.
- Do not convert the state to a `struct` with reference parameters (rounds 7/17 spill 12.6 MB) and do not hand-write `ldmatrix` PTX (round 15 lost 6 %).
- `using namespace nvcuda;` inside every device helper that names `wmma` (round 1 failed to compile on this).
- `cp_wait`, `cp_commit`, `__syncthreads()` never in divergent code.
- Judge by counters, not ncu durations (round 9 measured 3.01 ms in ncu and scored 4.94 ms; round 18 measured 3.10 ms and scored 3.01 ms).
