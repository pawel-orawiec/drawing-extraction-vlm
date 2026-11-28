#!/usr/bin/env bash
# Frozen P1.2 student (decision log 2026-11-28): merged 2B run 1 and the raw 2B (its P1.1
# baseline) on dev at 2560 px. Each step skips if done.
set -euo pipefail
cd "$(dirname "$0")/.."
REV=15852e8c16360a2fea060d615a32b45270f8a8fc
BENCH=build/benchmarks/p1.0-dev
U=(uv run --extra gpu --extra train)
one() {  # output dir, extra predict args...
  local out=$1; shift
  echo "== $(date -Is) predict $out"
  [[ -f $out/metrics.json ]] && return 0
  local resume=(); [[ -f $out/run.json ]] && resume=(--resume)
  "${U[@]}" drawing-predict --benchmark "$BENCH" --split dev --backend transformers \
    --model Qwen/Qwen3.5-2B --revision $REV --long-side 2560 --output "$out" "${resume[@]}" "$@" \
    | grep -E "^done|^error"
  "${U[@]}" drawing-eval --benchmark "$BENCH" --split dev --predictions "$out/predictions" \
    --output "$out/metrics.json" --per-sheet "$out/per_sheet.jsonl" | tail -n 3
}
one artifacts/p1.2/dev/qwen3.5-2b-r1-merged/2560 --adapter build/p1.2/r1-2B/adapter --merge-adapter
one artifacts/p1.1/dev/qwen3.5-2b/2560
echo "== $(date -Is) all finished"
