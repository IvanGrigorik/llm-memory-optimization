#!/usr/bin/env bash
# Run the five memory-suite benchmarks with method single_agent, 10 rounds each, one after the other.
# Usage: [CONFIGS=dir] [LABEL=name] scripts/run_memory_suite_single_agent.sh [gpu] [suite-log-to-wait-for]
#   CONFIGS: default configs/memory_suite_single_agent; LABEL (run-folder name part): default single_agent.
#   Without the catalog: CONFIGS=configs/memory_suite_single_agent_no_catalog LABEL=single_agent_no_catalog
#   gpu: default 1.
#   two-agent-suite-log: if given, first wait until that suite logs "memory suite finished"
#     (or its scripts/run_memory_suite.sh process is gone), so the two suites never overlap.
# A 2-round vector_add smoke test runs first; the queue stops if it does not complete.
# A failed benchmark does not stop the rest.
cd "$(dirname "$0")/.." || exit 1
wait_log="${2:-}"
if [ -n "$wait_log" ]; then
    echo "=== $(date -u +%FT%TZ) waiting for the two-agent suite ($wait_log)"
    until grep -q "memory suite finished" "$wait_log" 2>/dev/null || ! pgrep -f "scripts/run_memory_suite\.sh" > /dev/null; do
        sleep 60
    done
    sleep 30  # Let the last process release the per-user GPU job lock.
    echo "=== $(date -u +%FT%TZ) two-agent suite done"
fi
source scripts/local_cuda_env.sh
export CUDA_VISIBLE_DEVICES="${1:-1}"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
configs="${CONFIGS:-configs/memory_suite_single_agent}"
label="${LABEL:-single_agent}"

smoke="runs/${stamp}_${label}_smoke_vector_add_2rounds"
echo "=== $(date -u +%FT%TZ) start smoke test -> $smoke"
.venv/bin/memopt optimize --benchmark benchmarks/manifests/vector_add.yaml \
    --config "$configs/smoke_vector_add.yaml" --output "$smoke" 2>&1 | grep -v 'Provider List'
status="$(.venv/bin/python -c "import json, sys; print(json.load(open(sys.argv[1]))['status'])" "$smoke/internal/checkpoint.json" 2>/dev/null)"
echo "=== $(date -u +%FT%TZ) smoke test status: ${status:-missing}"
if [ "$status" != complete ]; then
    echo "=== single-agent smoke test did not complete; not starting the suite"
    exit 1
fi

for pair in transpose:memory_transpose gemm:memory_gemm histogram:memory_histogram \
            hotspot3d:rodinia_hotspot3d layernorm:kernelbench_layernorm; do
    name="${pair%%:*}" manifest="${pair#*:}"
    output="runs/${stamp}_memory_suite_${label}_${name}_10rounds"
    echo "=== $(date -u +%FT%TZ) start $name -> $output"
    .venv/bin/memopt optimize --benchmark "benchmarks/manifests/$manifest.yaml" \
        --config "$configs/$name.yaml" --output "$output" 2>&1 | grep -v 'Provider List'
    echo "=== $(date -u +%FT%TZ) end $name (exit ${PIPESTATUS[0]})"
    if [ "$name" = layernorm ]; then .venv/bin/python scripts/kernelbench_compare.py --run "$output"; fi
done
echo "=== $(date -u +%FT%TZ) $label memory suite finished"
