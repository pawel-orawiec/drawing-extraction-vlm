#!/usr/bin/env bash
# Score the 4B students on the selection set p1.2-select-v1 (spec docs/specs/p1-2a-selection-set.md):
# run 1 adapter, raw base, run 2 (vision LoRA) adapter, all at 2560 px. Resumable.
set -euo pipefail
cd "$(dirname "$0")/.."
REV=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
BENCH=build/benchmarks/p1.2-select
U=(uv run --extra gpu --extra train)

one() {  # name, extra predict args...
  local out=artifacts/p1.2/select/$1/2560; shift
  echo "== $(date -Is) predict $out"
  local resume=(); [[ -f $out/run.json ]] && resume=(--resume)
  "${U[@]}" drawing-predict --benchmark "$BENCH" --split dev --backend transformers \
    --model Qwen/Qwen3.5-4B --revision $REV --long-side 2560 --output "$out" "${resume[@]}" "$@" \
    | grep -E "^done|^error"
  "${U[@]}" drawing-eval --benchmark "$BENCH" --split dev --predictions "$out/predictions" \
    --output "$out/metrics.json" --per-sheet "$out/per_sheet.jsonl" | tail -n 3
}

one qwen3.5-4b-r1 --adapter build/p1.2/r1/adapter
one qwen3.5-4b-raw
one qwen3.5-4b-r2-vision --adapter build/p1.2/r2-vision/adapter
echo "== $(date -Is) all finished"
