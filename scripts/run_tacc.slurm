#!/bin/bash
#SBATCH --job-name=memopt
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=memopt-%j.log
#SBATCH --export=ALL

# Submit from the project root. Supply your site's account and partition with
# sbatch --account=<allocation> --partition=<gpu-partition> scripts/run_tacc.slurm.
# --export=ALL inherits exported model credentials; never put their values here.
set -euo pipefail

memopt_project_dir="${MEMOPT_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$memopt_project_dir"

# Example only: export MEMOPT_MODULES='cuda/<site-version> python/<site-version>'
# Use the actual module names provided by your cluster.
if [[ -n "${MEMOPT_MODULES:-}" ]]; then
    if ! type module >/dev/null 2>&1; then
        echo "The module command is unavailable; initialize the site environment before submitting." >&2
        exit 1
    fi
    read -r -a memopt_modules <<< "$MEMOPT_MODULES"
    module load "${memopt_modules[@]}"
fi

memopt_venv="${MEMOPT_VENV:-$memopt_project_dir/.venv}"
if [[ ! -x "$memopt_venv/bin/memopt" ]]; then
    echo "memopt is not installed in $memopt_venv; set MEMOPT_VENV to a prepared environment." >&2
    exit 1
fi

memopt_manifest="${MEMOPT_BENCHMARK:-benchmarks/manifests/vector_add.yaml}"
memopt_config="${MEMOPT_CONFIG:-configs/default.yaml}"
memopt_mode="${MEMOPT_MODE:-profiler_guided}"

memopt_command=(
    "$memopt_venv/bin/memopt" optimize
    --benchmark "$memopt_manifest"
    --config "$memopt_config"
    --mode "$memopt_mode"
)

# Arguments after the script path are passed directly to the CLI, e.g.
# sbatch ... scripts/run_tacc.slurm --cuda-arch sm_89
exec "${memopt_command[@]}" "$@"
