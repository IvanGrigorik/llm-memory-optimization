
Build on round 7 (fastest, 2.961 ms). Do **not** change the tile, the warp tile, the thread count, the copy unit mappings, BK, STAGES, LDB, split-K or the epilogue. Change **only how the per-thread copy state is held**, because that state is what is being spilled.

## 1. The measured problem
Round 7 runs at 128 registers/thread with **12.6 MB of local-memory traffic** (`L2 Theoretical Sectors Local` = 29.4 M on the `mma` line, 12.6 M on `ld_a`, 8.4 M on `ld_b`). The SASS shows the pattern `STL [R1+0x14], R6` / `LDL R2, [R1+0x14]`, `STL [R1], R18` / `LDL R3, [R1+0x20]`, `STL [R1+0x4]` … i.e. one small struct living at `[R1+0x00..0x2c]` in local memory and reloaded before every `cp.async` and every `ldmatrix`. That struct is `gemm_baseline::Pipe` (two `const __half*` plus two `unsigned`), which is passed as `Pipe& p` into `load_tile<ST>` / `k_iter<CUR>`; nvcc places such by-reference structs in local memory instead of registers. `long_scoreboard` is 8.47 per issued instruction and 18.7 % of all warp samples sit on those reload lines.

## 2. The change: no struct, no reference parameters
Delete `struct Pipe`. In `gemm_kernel` declare plain scalars:
```cpp
const __half* Ap = A + static_cast<std::size_t>(bm + ar) * K + kbase + ac;   // A: +kbase, then +BK per tile
const __half* Bp = B + static_cast<std::size_t>(kbase + rb) * N + bn + qb;   // B: +kbase, then +BK*N per tile
const unsigned sbase = static_cast<unsigned>(__cvta_generic_to_shared(smem));
```
Pass them **by value** and never by reference:
```cpp
template <int CUR, ...>
__device__ __forceinline__ void k_iter(const __half* Ap, const __half* Bp, unsigned sbase,
                                       const __half* aw, const __half* bw, AFrag (&a)[2], BFrag (&bf)[4],
                                       AccT (&acc)[2][4], bool do_load)
{
    cp_wait<0>();
    __syncthreads();
    if (do_load) {
        constexpr unsigned BASE = static_cast<unsigned>(CUR) * STAGE_B;   // shared stage base
        constexpr unsigned BB   = BASE + static_cast<unsigned>(A_BYTES);
        cp16o<BASE>(sbase, Ap);                        // A unit 0
        cp16o<BASE + AU>(sbase, Ap + A_ROWSKIP);       // A unit 1
        cp16o<BB>(sbase, Bp);                          // B units 0..3
        cp16o<BB + BU>(sbase, Bp + B_ROWSKIP);
        cp16o<BB + 2*BU>(sbase, Bp + 2*B_ROWSKIP);
        cp16o<BB + 3*BU>(sbase, Bp + 3*B_ROWSKIP);
    }
    cp_commit();
    compute_stage<CUR>(aw, bw, a, bf, acc);
}
```
and advance the two pointers at the **call site**, so no reference is ever needed:
```cpp
for (int kt = 0; kt < KTILES; kt += 2) {
    const bool d0 = kt + 1 < KTILES, d1 = kt + 2 < KTILES;
    k_iter<0>(Ap, Bp, sbase, aw, bw, a, bf, acc, d0);
    if (d0) { Ap += BK; Bp += BKN; }
    k_iter<1>(Ap, Bp, sbase, aw, bw, a, bf, acc, d1);
    if (d1) { Ap += BK; Bp += BKN; }
}
```
Keep `+kbase` on both pointers (dropping it on B was rejected twice in round 4). Keep the load-before-compute order inside `k_iter` (wait, barrier, refill, commit, compute) and keep `cp_wait`/`cp_commit`/`__syncthreads()` outside divergent code — `if (do_load)` is uniform (depends only on `kt`).

`compute_stage` must also take no references to state: it already gets `aw`, `bw`, the fragment arrays and `acc`; inside it derive `sa = aw + CUR*STAGE_H` and `sb = bw + CUR*STAGE_H + A_TILE` as today. Round 7's fragment schedule stays **exactly** as it is: `a[2]` single buffered, `bf[4]` recycled after its last use inside the `j` loop, `acc[2][4]`, 6 ldmatrix + 8 mma per kk step, all addresses `base + immediate`.

## 3. Register rules for the new shape of the code
- Live per thread: `Ap`, `Bp` (4 regs), `sbase` (1), loop counter, and the 88 fragment registers (a 8 + bf 16 + acc 64). No arrays of pointers, no per-step pointer variables, no `const __half*` temporaries inside the kk loop.
- `__launch_bounds__(512)` stays (1 block/SM, 100352 B of shared memory, 16 warps/SM).

## 4. Acceptance check before submitting
The built kernel must report **`Local Memory Spilling Requests = 0`** and **no `LDL`/`STL` instructions in the inner loop** (round 7 has 12.6 MB and 20 such instructions). If it still spills, apply exactly one of these, in this order, and say which: (a) `#pragma unroll 2` on the kk loop to shorten live ranges; (b) load `a[0]` and `a[1]` immediately before their first `mma` instead of at the top of the kk step.

## 5. Expected effect
Removing 18.7 % of warp samples (`long_scoreboard` 8.47 -> ~2) plus the `mio_throttle` (5.03) and `wait` (3.82) that queue behind it should take the tensor pipe from 61 % to ~80 % of peak: kernel time 3.10 -> ~2.4 ms, measured ~2.3 ms.

## 6. Pitfalls
- Rounds 8 and 9 both regressed while keeping this struct; do not combine this round with any other change (no A-unit remap, no warp-tile change, no bf[2] passes).
- `using namespace nvcuda;` must be inside every device helper that names `wmma` (round 1 failed to compile on this).
- `cp16o` needs the shared address in a register and the stage offset as an immediate template argument — keep that form; do not add the offset with an `add` instruction.
- No tails (1024/128=8, 1024/256=4, KTILES=1024); every C element written by exactly 4 blocks; never skip the `cudaMemsetAsync`; keep `cudaFuncSetAttribute(..., 100352)`.
