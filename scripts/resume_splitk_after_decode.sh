#!/usr/bin/env bash
# Resume the split-k two-agent run on GPU 1 once the decode two-agent run there has ended.
cd "$(dirname "$0")/.." || exit 1
source scripts/local_cuda_env.sh
export CUDA_VISIBLE_DEVICES=1
until grep -q "end final_gemm_decode_m1_two_agent_rlm_20rounds" runs/_queue/gpu1.log; do sleep 60; done
echo "$(date -u +%FT%TZ) resume final_splitk_k256k_two_agent_rlm_20rounds" >> runs/_queue/gpu1.log
for try in 1 2 3 4 5 6 7 8 9 10; do
  .venv/bin/memopt optimize --resume runs/20261130T083318Z_final_splitk_k256k_two_agent_rlm_20rounds 2>&1 | grep --line-buffered -v 'Provider List' >> runs/20261130T083318Z_final_splitk_k256k_two_agent_rlm_20rounds.log
  grep -q "Another memopt GPU job is running" <(tail -5 runs/20261130T083318Z_final_splitk_k256k_two_agent_rlm_20rounds.log) || break
  sleep 60
done
echo "$(date -u +%FT%TZ) end resumed final_splitk_k256k_two_agent_rlm_20rounds" >> runs/_queue/gpu1.log
