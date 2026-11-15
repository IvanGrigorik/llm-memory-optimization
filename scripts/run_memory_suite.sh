#!/usr/bin/env bash
# Run the five memory-suite benchmarks one after the other, 10 rounds each.
# Usage: scripts/run_memory_suite.sh [gpu]   (default GPU 1). A failed benchmark does not stop the rest.
cd "$(dirname "$0")/.." || exit 1
source scripts/local_cuda_env.sh
export CUDA_VISIBLE_DEVICES="${1:-1}"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
for pair in transpose:memory_transpose gemm:memory_gemm histogram:memory_histogram \
            hotspot3d:rodinia_hotspot3d layernorm:kernelbench_layernorm; do
    name="${pair%%:*}" manifest="${pair#*:}"
    output="runs/${stamp}_memory_suite_${name}_10rounds"
    echo "=== $(date -u +%FT%TZ) start $name -> $output"
    .venv/bin/memopt optimize --benchmark "benchmarks/manifests/$manifest.yaml" \
        --config "configs/memory_suite/$name.yaml" --output "$output" 2>&1 | grep -v 'Provider List'
    echo "=== $(date -u +%FT%TZ) end $name (exit ${PIPESTATUS[0]})"
    if [ "$name" = layernorm ]; then .venv/bin/python scripts/kernelbench_compare.py --run "$output"; fi
done
echo "=== $(date -u +%FT%TZ) memory suite finished"
