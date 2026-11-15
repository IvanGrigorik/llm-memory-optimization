#!/usr/bin/env bash
# Source from Bash after installing the project-local CUDA components.
memopt_project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
memopt_site_packages="$("$memopt_project_root/.venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
memopt_cuda_root="$memopt_site_packages/nvidia/cu13"
export PATH="$memopt_project_root/.cuda/sanitizer/bin:$memopt_cuda_root/bin:$memopt_project_root/.cuda/nsight-compute/nsight-compute-2026.1.1:$PATH"
export LD_LIBRARY_PATH="$memopt_cuda_root/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_HOME="$memopt_cuda_root"
unset memopt_project_root memopt_site_packages memopt_cuda_root
