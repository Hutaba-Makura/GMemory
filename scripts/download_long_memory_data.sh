#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "${repo_dir}/data/longmemeval" "${repo_dir}/data/locomo"

curl -fL --retry 3 \
  https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json \
  -o "${repo_dir}/data/longmemeval/longmemeval_s_cleaned.json"
curl -fL --retry 3 \
  https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json \
  -o "${repo_dir}/data/locomo/locomo10.json"

python - "${repo_dir}" <<'PY'
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
paths = [
    root / "data/longmemeval/longmemeval_s_cleaned.json",
    root / "data/locomo/locomo10.json",
]
for path in paths:
    with path.open(encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list) or not records:
        raise SystemExit(f"Invalid or empty dataset: {path}")
    print(f"validated {path}: {len(records)} top-level records")
PY
