#!/usr/bin/env bash
set -euo pipefail

model="${QWEN_MODEL:-Qwen/Qwen3-14B}"
port="${VLLM_PORT:-8000}"
tensor_parallel="${TENSOR_PARALLEL_SIZE:-1}"
max_model_len="${MAX_MODEL_LEN:-32768}"
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME="${HF_HOME:-${repo_dir}/.hf-cache}"

exec vllm serve "${model}" \
  --served-model-name "${model}" \
  --host 127.0.0.1 \
  --port "${port}" \
  --tensor-parallel-size "${tensor_parallel}" \
  --max-model-len "${max_model_len}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.90}" \
  --enable-prefix-caching
