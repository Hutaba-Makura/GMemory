#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_dir}"

export OPENAI_API_BASE="${OPENAI_API_BASE:-http://127.0.0.1:${VLLM_PORT:-8000}/v1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-local-vllm}"
export QWEN_ENABLE_THINKING="${QWEN_ENABLE_THINKING:-false}"
export ALFWORLD_DATA="${ALFWORLD_DATA:-${repo_dir}/.alfworld-data}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${repo_dir}/.matplotlib-cache}"
# Keep retrieval embeddings off the GPU occupied by the vLLM server. On g19,
# physical GPU 2 is available for the evaluator by default.
export EMBEDDING_DEVICE="${EMBEDDING_DEVICE:-cuda:2}"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,${NO_PROXY}}"
export no_proxy="${NO_PROXY}"
model="${QWEN_MODEL:-Qwen/Qwen3-8B-AWQ}"
limit_args=()
if [[ -n "${LIMIT:-}" ]]; then
  limit_args=(--limit "${LIMIT}")
fi

python - "${OPENAI_API_BASE}" "${model}" <<'PY'
import json
import sys
import urllib.error
import urllib.request

base_url = sys.argv[1].rstrip("/")
expected_model = sys.argv[2]
try:
    with urllib.request.urlopen(f"{base_url}/models", timeout=5) as response:
        payload = json.load(response)
except Exception as error:
    raise SystemExit(
        f"vLLM health check failed at {base_url}/models: {error}\n"
        "Start scripts/serve_qwen3_8b.sh on the same host and wait until it is ready."
    )

models = [item.get("id") for item in payload.get("data", [])]
if expected_model not in models:
    raise SystemExit(
        f"Expected model {expected_model!r}, but endpoint serves {models!r}. "
        "Check that VLLM_PORT matches in both terminals."
    )
print(f"vLLM ready: {expected_model} at {base_url}")
PY

for dataset in longmemeval_s locomo; do
  python tasks/run.py \
    --task "${dataset}" \
    --reasoning io \
    --mas_memory "${MAS_MEMORY:-g-memory}" \
    --max_trials 1 \
    --mas_type single \
    --model "${model}" \
    --successful_topk "${SUCCESSFUL_TOPK:-5}" \
    --failed_topk "${FAILED_TOPK:-1}" \
    --insights_topk "${INSIGHTS_TOPK:-3}" \
    "${limit_args[@]}"
done
