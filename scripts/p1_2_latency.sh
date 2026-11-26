#!/usr/bin/env bash
# Rule-1 latency (AGENTS.md) of the fine-tuned P1.2 students, run-1 recipe, on dev at
# 2560 px: 20 warmup + 200 timed requests, batch 1, LoRA unmerged, fla-core kernels.
# An existing result file is skipped (drawing-latency never overwrites).
set -euo pipefail
cd "$(dirname "$0")/.."
BENCH=build/benchmarks/p1.0-dev
OUT=artifacts/p1.2/dev/latency
U=(uv run --extra gpu --extra train)
mkdir -p "$OUT"

one() {  # name, model, revision, adapter
  echo "== $(date -Is) latency $1"
  [[ -f $OUT/$1-2560.json ]] && return 0
  "${U[@]}" drawing-latency --benchmark "$BENCH" --model "$2" --revision "$3" --adapter "$4" \
    --long-side 2560 --output "$OUT/$1-2560.json" | grep -E "^seconds|^error"
}

one qwen3.5-2b-r1 Qwen/Qwen3.5-2B 15852e8c16360a2fea060d615a32b45270f8a8fc build/p1.2/r1-2B/adapter
one qwen3.5-0.8b-r1 Qwen/Qwen3.5-0.8B 2fc06364715b967f1860aea9cf38778875588b17 build/p1.2/r1-0.8B/adapter
one qwen3.5-4b-r1 Qwen/Qwen3.5-4B 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a build/p1.2/r1/adapter
echo "== $(date -Is) all finished"
