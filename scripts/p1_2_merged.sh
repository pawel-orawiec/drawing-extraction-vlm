#!/usr/bin/env bash
# Merged-adapter check (spec docs/specs/p1-2-finetune.md, decision log 2026-11-27): run-1
# adapters of the 2B and 4B merged into the BF16 weights, scored on p1.2-select-v1 and
# timed on dev (rule 1), at 2560 px. Each step skips if done.
set -euo pipefail
cd "$(dirname "$0")/.."
U=(uv run --extra gpu --extra train)

one() {  # name, model, revision, adapter
  local out=artifacts/p1.2/select/$1-merged/2560 bench=build/benchmarks/p1.2-select
  echo "== $(date -Is) predict $out"
  if [[ ! -f $out/metrics.json ]]; then
    local resume=(); [[ -f $out/run.json ]] && resume=(--resume)
    "${U[@]}" drawing-predict --benchmark $bench --split dev --backend transformers \
      --model "$2" --revision "$3" --adapter "$4" --merge-adapter --long-side 2560 \
      --output "$out" "${resume[@]}" | grep -E "^done|^error"
    "${U[@]}" drawing-eval --benchmark $bench --split dev --predictions "$out/predictions" \
      --output "$out/metrics.json" --per-sheet "$out/per_sheet.jsonl" | tail -n 3
  fi
  local lat=artifacts/p1.2/dev/latency/$1-merged-2560.json
  echo "== $(date -Is) latency $lat"
  [[ -f $lat ]] || "${U[@]}" drawing-latency --benchmark build/benchmarks/p1.0-dev \
    --model "$2" --revision "$3" --adapter "$4" --merge-adapter --long-side 2560 \
    --output "$lat" | grep -E "^seconds|^error"
}

one qwen3.5-2b-r1 Qwen/Qwen3.5-2B 15852e8c16360a2fea060d615a32b45270f8a8fc build/p1.2/r1-2B/adapter
one qwen3.5-4b-r1 Qwen/Qwen3.5-4B 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a build/p1.2/r1/adapter
echo "== $(date -Is) all finished"
