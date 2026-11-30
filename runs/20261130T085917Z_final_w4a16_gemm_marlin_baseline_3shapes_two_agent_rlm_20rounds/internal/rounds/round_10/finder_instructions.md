Base: round 9. Only kernel.cuh changes. This round makes ONE thing a compile-time choice: the issue order inside fetch_to_shared. Everything else in round 9 stays byte-identical.

WHY
Measured per-case times (ms):
  round 7 (A-first, B second):  m1 0.04221   m16 0.04301   m64 0.04710
  round 9 (B-first, A last):    m1 0.04275   m16 0.04301   m64 0.04627
B-first helps the m>16 shape by 0.83 us (1.8%) and costs the m<=16 shapes 0.54 us on m1 (m16 unchanged). The m>16 instantiation is the one where B is issued behind 4 L2-resident A copies per tile and the DRAM stream is the bottleneck; the m<=16 instantiation has a different A/B instruction mix and prefers the round-7 order. Both orders are correct and the choice is a property of the instantiation (like thread_k), not of the data - so make it a template constant and get both numbers at once. Target product of the three times: 0.04221 x 0.04301 x 0.04627, versus 0.04221 x 0.04301 x 0.04710 (round 7) and 0.04275 x 0.04301 x 0.04627 (round 9).

THE CHANGE
1. Add a compile-time flag derived from the existing template parameters, next to the other constexprs in the kernel body:
       constexpr bool b_first = (thread_m_blocks > 1);
   This is true for the (2,8,8,8)/(3,8,8,8)/(4,8,8,8) instantiations and false for (1,8,8,-1)/(1,8,8,8). Do not add a kernel parameter and do not read prob_m - the flag must be a compile-time constant so the unused branch disappears.
2. In fetch_to_shared, factor the three copy blocks into three lambdas that close over the same variables, so the order can be selected without duplicating code:
       auto copy_b = [&] () {
         int4* sh_b_stage = sh_b + b_sh_stage * pipe;
         #pragma unroll
         for (int i = 0; i < b_sh_wr_iters; i++) {
           cp_async4_stream(&sh_b_stage[b_sh_wr_delta * i + b_sh_wr], B_ptr[i]);
           B_ptr[i] += b_gl_rd_delta_o;
         }
       };
       auto copy_s = [&] () {
         if (group_blocks != -1 && pipe % (group_blocks / thread_k_blocks) == 0) {
           int4* sh_s_stage = sh_s + s_sh_stage * pipe;
           if (s_sh_wr_pred) cp_async4_stream(&sh_s_stage[s_sh_wr], &s[s_gl_rd]);
           s_gl_rd += s_gl_rd_delta;
         }
       };
       auto copy_a = [&] () {
         int4* sh_a_stage = sh_a + a_sh_stage * pipe;
         #pragma unroll
         for (int i = 0; i < a_sh_wr_iters; i++)
           cp_async4_pred(&sh_a_stage[a_sh_wr_trans[i]],
                          &A[a_gl_rd_delta_i * i + a_gl_rd + a_gl_rd_delta_o * a_off],
                          a_sh_wr_pred[i]);
       };
       if (pred) {
         if (b_first) { copy_b(); copy_s(); copy_a(); }   // round 9's order for m > 16
         else         { copy_a(); copy_b(); copy_s(); }   // round 7's order for m <= 16
       }
       cp_async_fence();
   The B pointer bump (B_ptr[i] += b_gl_rd_delta_o) and the s_gl_rd advance must happen exactly once per tile, in whichever order is selected - both are inside the lambdas, so that holds. All three blocks must stay inside the SAME commit group and before the single cp_async_fence().
3. Do not change anything else. In particular keep from round 9: sh_a = sh; sh_b = sh_a + stages*a_sh_stage; sh_s = sh_b + stages*b_sh_stage; cp_async_wait<stages - 2>(); the `a_gl_rd += a_gl_rd_delta_o * (stages - 1);` in start_pipes; the single call site fetch_to_shared((pipe + stages - 1) % stages, pipe, slice_iters >= stages); sh_a_stage = sh_a + a_sh_stage * pipe in fetch_to_registers; STAGES_SMALL = 6 for (1,8,8,-1)/(1,8,8,8) with 75,264 B; STAGES_K128 = 4 for (2,8,8,8)/(3,8,8,8)/(4,8,8,8) with 66,560/82,944/99,328 B; the round-7 B repack in prepare_w4a16_weights and the five B-addressing lines; thread_k = thread_n = 128; blocks = min(prob_n/thread_n, sms); the scale layout; the patch-barrier lines; the reductions and write_result; the literal kernel name and both interfaces.

CONTEXT (so you do not restructure anything else)
The m1 kernel is 29.89 us at 779 GB/s = 85.7% of the ncu DRAM peak, with 22.54 MB of its 23.28 MB being the irreducible 4-bit weights; m1/m16 are ~1 us from their DRAM floor and the measured per-call fixed cost is ~12.3 us on every shape. m64's kernel is ~34 us against a 31.5 us floor. Total remaining headroom across all three shapes is 2-3%, so this round is a pure A/B of issue order and must not be combined with any other idea.

PITFALLS
- `if (b_first)` must be on a compile-time constant; if the compiler cannot fold it, both orders will execute and B/s pointers will advance twice per tile (wrong results, not just slow). Verify b_first is `constexpr`/template-derived and that the lambdas are only called from the two branches.
- Keep the lambdas capturing by reference ([&]) and defined inside the kernel body so the `#pragma unroll` loops still see compile-time indices; do not convert any shared index into a runtime value.
- Do not add __launch_bounds__; (4,8,8,8) must stay 1 block/SM with no spills.
- Do not change the number of cp.async commit groups: exactly one fence per tile, as now.
- You cannot compile or profile. In your summary, state the value of b_first for each instantiation, paste the final fetch_to_shared text, and confirm by diff against round 9 that the only changes are the flag plus the lambda factoring/order selection.