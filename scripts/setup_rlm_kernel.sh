#!/usr/bin/env bash
# Create the RLM agents' kernel interpreter (rlm.kernel_python): a separate venv with only
# ipykernel and dill, so the sandboxed agent cannot use compilers or profilers from .venv.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python="${PYTHON:-python3.12}"
"$python" -m venv "$root/.rlm-kernel"
"$root/.rlm-kernel/bin/pip" install --quiet "ipykernel>=6.29,<8" "dill>=0.3.8,<1"
echo "RLM kernel ready: $root/.rlm-kernel/bin/python"
