#!/usr/bin/env bash
set -euo pipefail

# The official 4-bit AWQ checkpoint leaves enough room for a useful KV cache
# on the 16 GiB GPU available on g19.
model="${QWEN_MODEL:-Qwen/Qwen3-8B-AWQ}"
port="${VLLM_PORT:-8000}"
tensor_parallel="${TENSOR_PARALLEL_SIZE:-1}"
max_model_len="${MAX_MODEL_LEN:-16384}"
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME="${HF_HOME:-${repo_dir}/.hf-cache}"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,${NO_PROXY}}"
export no_proxy="${NO_PROXY}"

if ! python - "${port}" <<'PY'
import socket
import sys

port = int(sys.argv[1])
with socket.socket() as sock:
    try:
        sock.bind(("127.0.0.1", port))
    except OSError:
        raise SystemExit(1)
PY
then
  echo "Port ${port} is already in use." >&2
  echo "Choose another free port, for example: VLLM_PORT=18000 bash scripts/serve_qwen3_8b.sh" >&2
  exit 1
fi

exec vllm serve "${model}" \
  --served-model-name "${model}" \
  --host 127.0.0.1 \
  --port "${port}" \
  --tensor-parallel-size "${tensor_parallel}" \
  --max-model-len "${max_model_len}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.80}" \
  --enable-prefix-caching
