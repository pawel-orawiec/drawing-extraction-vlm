#!/usr/bin/env bash
# Create or sync a P1.3 engine environment from its committed lock.
# Usage: scripts/p1_3_env.sh vllm|quant
# The venvs and the uv cache live on /data (large; outside the root disk).
set -euo pipefail
name="$1"
root="$(cd "$(dirname "$0")/.." && pwd)"
data="${P13_DATA:-/data/drawing-extraction-vlm}"
export UV_CACHE_DIR="$data/uv-cache"
export UV_PROJECT_ENVIRONMENT="$data/envs/$name"
cd "$root/envs/$name"
uv lock
uv sync --frozen
"$UV_PROJECT_ENVIRONMENT/bin/python" -c "import sys; print(sys.version)"
