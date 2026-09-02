#!/usr/bin/env bash
set -euo pipefail

client_env="${CONDA_ENV_NAME:-gmemory-qwen3}"
server_env="${VLLM_CONDA_ENV_NAME:-gmemory-vllm}"
tmp_dir="${PIP_TMPDIR:-$(pwd)/.pip-tmp}"
mkdir -p "${tmp_dir}"

conda create -y -n "${client_env}" python=3.12 pip
TMPDIR="${tmp_dir}" conda run -n "${client_env}" python -m pip install --upgrade pip
TMPDIR="${tmp_dir}" conda run -n "${client_env}" python -m pip install -r requirements-local.txt

# Keep the inference server isolated: vLLM and the research repository pin
# incompatible versions of several shared packages. They communicate via HTTP.
conda create -y -n "${server_env}" python=3.12 pip
TMPDIR="${tmp_dir}" conda run -n "${server_env}" python -m pip install --upgrade pip
TMPDIR="${tmp_dir}" conda run -n "${server_env}" python -m pip install -r requirements-vllm.txt

echo "Client ready: conda activate ${client_env}"
echo "Server ready: conda activate ${server_env}"
