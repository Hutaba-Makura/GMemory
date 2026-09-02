#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${repo_dir}"

export OPENAI_API_BASE="${OPENAI_API_BASE:-http://127.0.0.1:${VLLM_PORT:-8000}/v1}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-local-vllm}"
export QWEN_ENABLE_THINKING="${QWEN_ENABLE_THINKING:-false}"
export ALFWORLD_DATA="${ALFWORLD_DATA:-${repo_dir}/.alfworld-data}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${repo_dir}/.matplotlib-cache}"
model="${QWEN_MODEL:-Qwen/Qwen3-14B}"
limit_args=()
if [[ -n "${LIMIT:-}" ]]; then
  limit_args=(--limit "${LIMIT}")
fi

for dataset in longmemeval_s locomo; do
  python tasks/run.py \
    --task "${dataset}" \
    --reasoning io \
    --mas_memory "${MAS_MEMORY:-g-memory}" \
    --max_trials 1 \
    --mas_type single \
    --model "${model}" \
    --successful_topk "${SUCCESSFUL_TOPK:-5}" \
    --insights_topk "${INSIGHTS_TOPK:-0}" \
    "${limit_args[@]}"
done
