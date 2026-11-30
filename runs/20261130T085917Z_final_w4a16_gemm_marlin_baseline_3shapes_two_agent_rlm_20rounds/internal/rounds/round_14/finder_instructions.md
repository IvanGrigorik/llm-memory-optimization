Base: round 13 (best measured so far: 0.04258 / 0.04301 / 0.04622). Start from round 13's kernel.cuh verbatim. Only kernel.cuh changes. ONE change, inside thread_block_reduce only. Nothing else in the kernel or the host code moves.

WHERE THE REMAINING TIME IS
m1 and m16 are at their floor (kernel 29.89 us at 779 GB/s, 23.28 MB, of which 22.54 MB is irreducible 4-bit weights; the measured per-call fixed cost is ~12.7 us on every shape). m64 is the only shape above its floor: ~34 us of kernel for 24.5 MB where m1's efficiency would give 31.5 us. The one thing m64 does that m1/m16 do NOT do is a 4x deeper in-block reduction: with thread_n_blocks = 8 and 256 threads the kernel always splits k into 4 warp-groups (k_groups = (threads/32)/(thread_n_blocks/4) = 4) and thread_block_reduce merges them. Its loop is `for (m_block = 0; m_block < thread_m_blocks; m_block++) { ... }` with a __syncthreads() INSIDE both the log-reduction loop and the m_block loop, so the tail executes thread_m_blocks*3 barriers serially: 3 for m1/m16 (thread_m_blocks = 1) but 12 for m64 (thread_m_blocks = 4), plus 4 sequential shared-memory round trips of 16 KB each. That is a serial tail of roughly 0.4-1.0 us that exists only on the m64 path.

THE CHANGE - reduce all thread_m_blocks at once, with one barrier per reduction level instead of one per (level, m_block)
In thread_block_reduce, hoist the m_block loop INSIDE the `for (int i = red_off; i > 0; i /= 2)` loop and give each m_block its own region of the reduction buffer. Concretely, replace the body with:
    constexpr int red_off = threads / b_sh_stride / 2;
    if (red_off >= 1) {
      constexpr int RED_MB = b_sh_stride * 16;   // 1024 int4 = 16 KB per m_block
      int red_idx = threadIdx.x / b_sh_stride;
      constexpr int red_sh_stride = b_sh_stride * 4 * 2;   // 512, unchanged
      constexpr int red_sh_delta = b_sh_stride;            // 64, unchanged
      int red_sh_rd = red_sh_stride * (threadIdx.x / b_sh_stride) + (threadIdx.x % b_sh_stride);
      #pragma unroll
      for (int i = red_off; i > 0; i /= 2) {
        if (i <= red_idx && red_idx < 2 * i) {
          #pragma unroll
          for (int m_block = 0; m_block < thread_m_blocks; m_block++) {
            int base = RED_MB * m_block;
            #pragma unroll
            for (int j = 0; j < 4 * 2; j++) {
              int red_sh_wr = base + red_sh_delta * j + (red_sh_rd - red_sh_stride * i);
              if (i < red_off) {
                float* c_rd = reinterpret_cast<float*>(&sh[base + red_sh_delta * j + red_sh_rd]);
                float* c_wr = reinterpret_cast<float*>(&sh[red_sh_wr]);
                #pragma unroll
                for (int k = 0; k < 4; k++)
                  reinterpret_cast<FragC*>(frag_c)[4 * 2 * m_block + j][k] += c_rd[k] + c_wr[k];
              }
              sh[red_sh_wr] = reinterpret_cast<int4*>(&frag_c)[4 * 2 * m_block + j];
            }
          }
        }
        __syncthreads();
      }
      if (red_idx == 0) {
        #pragma unroll
        for (int m_block = 0; m_block < thread_m_blocks; m_block++) {
          int base = RED_MB * m_block;
          #pragma unroll
          for (int i = 0; i < 4 * 2; i++) {
            float* c_rd = reinterpret_cast<float*>(&sh[base + red_sh_delta * i + red_sh_rd]);
            #pragma unroll
            for (int j = 0; j < 4; j++)
              reinterpret_cast<FragC*>(frag_c)[4 * 2 * m_block + i][j] += c_rd[j];
          }
        }
      }
      __syncthreads();
    }
So: two barriers inside the reduction loop (i = red_off, i = 1) plus the single final one, for every thread_m_blocks, instead of thread_m_blocks * 3. The per-m_block base offset RED_MB = 1024 int4 = 16 KB is exactly the span the original code touches for one m_block (index range [0, 1024) int4: for i = red_off the writing groups 2,3 land in [0, 512) and [512, 1024), for i = 1 group 1 reads [0,512) and [512,1024) and writes [0,512), and group 0 reads [0,512)), so the regions of different m_blocks cannot overlap. Verify this bound before compiling.

FOOTPRINT CHECK (already done, confirm it): the reduce buffer needs thread_m_blocks * 16 KB = 16 / 32 / 48 / 64 KB for thread_m_blocks = 1 / 2 / 3 / 4, and the dynamic shared memory of the matching instantiations is 37,632 / 66,560 / 82,944 / 99,328 B, so it always fits (the pipeline is fully drained before thread_block_reduce runs, so reusing sh[] is safe - that is already what the original code does).

KEEP UNCHANGED: everything else in round 13 - the three-lambda fetch_to_shared with b_first, stages (3 for (1,8,8,*), 4 for (2/3/4,8,8,8)) and their smem constants, the round-7 B repack and five B-addressing lines, thread_k = thread_n = 128, blocks = min(prob_n/thread_n, sms), the scale fetch, the patch-barrier lines, global_reduce / barrier_acquire / barrier_release (still never entered for the timed shapes), write_result, the literal kernel name, both interfaces, one cudaLaunchKernel per timed call, no __launch_bounds__.

WHY m1/m16 ARE SAFE: for thread_m_blocks = 1 the new code issues exactly the same three barriers and the same shared indices (base = 0) as before, so the m<=16 instantiations compile to the same reduction. Do not "optimise" them further in this round.

PITFALLS
- The final `__syncthreads()` after the readback must stay: write_result() reuses sh[] and would otherwise race with group 0's reads.
- Do not drop the `if (i < red_off)` guard around the accumulate: at the first level nothing has been written yet.
- Keep the accumulators indexed as frag_c[4*2*m_block + j] / [4*2*m_block + i]; the m_block index must match the original loop's.
- Do not touch global_reduce, and do not enable it for any timed shape.
- You cannot compile or profile. In your summary: state the barrier count before/after for thread_m_blocks = 1 and 4, the reduce footprint vs the smem size for each reachable instantiation, and paste the final thread_block_reduce.