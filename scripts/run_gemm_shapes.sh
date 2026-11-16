#!/usr/bin/env bash
# Shape-specific GEMM suite: shapes x methods (two_agent, single_agent, single_agent_no_catalog), 10 rounds each,
# one after the other. Each shape runs all its methods before the next shape starts. After every completed run,
# scripts/gemm_compare.py (system python3 with PyTorch) times baseline, best, cuBLAS and torch.compile.
# Usage: scripts/run_gemm_shapes.sh [gpu]   (default 1). Configs: $CONFIG_ROOT/<method>/<shape>.yaml.
# Optional environment: CONFIG_ROOT (default configs/gemm_shapes), SHAPES, METHODS (space-separated lists),
# LABEL (appended to run folder names, e.g. "_haiku"). A failed run does not stop the rest.
# SUITE=memory_suite2 runs benchmarks/manifests/memory_<shape>.yaml instead (no cuBLAS comparison), e.g.
#   SUITE=memory_suite2 CONFIG_ROOT=configs/memory_suite2/haiku SHAPES="spmv scan" LABEL=_haiku scripts/run_gemm_shapes.sh 0
cd "$(dirname "$0")/.." || exit 1
export CUDA_VISIBLE_DEVICES="${1:-1}"
config_root="${CONFIG_ROOT:-configs/gemm_shapes}"
suite="${SUITE:-gemm}"
if [ "$suite" = gemm ]; then default_shapes="square_16k mlp_prefill decode_m32 splitk_k256k wide_k256" prefix=gemm_
else default_shapes="spmv paged_attention scan scatter_add w4a16_gemv" prefix=memory_; fi
shapes="${SHAPES:-$default_shapes}"
methods="${METHODS:-two_agent single_agent single_agent_no_catalog}"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
for shape in $shapes; do
    for method in $methods; do
        output="runs/${stamp}_${suite}_${shape}_${method}${LABEL}_10rounds"
        echo "=== $(date -u +%FT%TZ) start $shape $method -> $output"
        (source scripts/local_cuda_env.sh
         .venv/bin/memopt optimize --benchmark "benchmarks/manifests/$prefix$shape.yaml" \
             --config "$config_root/$method/$shape.yaml" --output "$output" 2>&1 | grep -v 'Provider List'
         exit "${PIPESTATUS[0]}")
        echo "=== $(date -u +%FT%TZ) end $shape $method (exit $?)"
        [ "$suite" = gemm ] && python3 scripts/gemm_compare.py --run "$output" 2>&1 | grep -v -i warning | tail -3
    done
done
echo "=== $(date -u +%FT%TZ) $suite suite finished"
