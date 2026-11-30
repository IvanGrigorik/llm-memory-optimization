Repair of attempt 1 (correctness, g = 2 shapes only: m64 and the m33 shape). The scale-ring copy read `s_gl_rd` before the group advance, so every second k tile fetched the NEXT group's scales; on small-n shapes the last tile of a slice read one group past packed_s (OOB -> kernel aborted, outputs left NaN). Fix: copy first, then advance when the just-copied tile ends a group (s_tile counts tiles fetched in the current slice, reset in start_pipes):
  if (group_blocks != -1) {
    constexpr int s_group_tiles = (group_blocks == -1) ? 1 : (group_blocks / thread_k_blocks);
    int4* sh_s_stage = sh_s + s_sh_stage * pipe;
    if (s_sh_wr_pred) cp_async4_stream(&sh_s_stage[s_sh_wr], &s[s_gl_rd]);
    s_tile++;
    if (s_group_tiles == 1 || (s_tile % s_group_tiles) == 0) s_gl_rd += s_gl_rd_delta;
  }
fetch_to_registers now reads `sh_s + s_sh_stage * pipe`; the patch __syncthreads() in the main loop stays deleted; STAGES_BIG = 5 for (4,16,4,8) kept (84480 B smem, 1 block/SM). m1/m16 (s_group_tiles == 1) are bit-identical to round 1: copy then advance every tile, slot index pipe. prepare, CALL_IF list, grid sizing, the group_blocks == -1 path and the reductions are unchanged.
