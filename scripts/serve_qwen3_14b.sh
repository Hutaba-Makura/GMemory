#!/usr/bin/env bash
set -euo pipefail

echo "Qwen3-14B does not fit on this 16 GiB GPU; starting Qwen3-8B-AWQ instead." >&2
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/serve_qwen3_8b.sh"
