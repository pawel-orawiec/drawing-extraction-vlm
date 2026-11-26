#!/usr/bin/env bash
# P1.2 smaller students (spec docs/specs/p1-2-finetune.md, decision log 2026-11-26):
# Qwen3.5-2B and Qwen3.5-0.8B trained with the run-1 recipe, scored on the selection
# set p1.2-select-v1 at 2560 px; raw bases scored last. Each step skips if done.
set -euo pipefail
cd "$(dirname "$0")/.."
BENCH=build/benchmarks/p1.2-select
U=(uv run --extra gpu --extra train)
declare -A REV=([2B]=15852e8c16360a2fea060d615a32b45270f8a8fc [0.8B]=2fc06364715b967f1860aea9cf38778875588b17)

train() {  # size
  local run=build/p1.2/r1-$1 art=artifacts/p1.2/r1-$1
  echo "== $(date -Is) train $run"
  [[ -f $run/train.json ]] || "${U[@]}" drawing-train --dataset build/train/p1.2-v1 --output "$run" \
    --model "Qwen/Qwen3.5-$1" --revision "${REV[$1]}" --long-side 2560 --epochs 1 --grad-accum 8 \
    --eval-every 50 --val-limit 50 | grep -E "^step .*0/|^val|^done|^error"
  mkdir -p "$art" && cp "$run"/train.json "$run"/steps.jsonl "$run"/val.jsonl "$art"/
}

select_score() {  # size, name, extra predict args...
  local size=$1 out=artifacts/p1.2/select/$2/2560; shift 2
  echo "== $(date -Is) predict $out"
  [[ -f $out/metrics.json ]] && return 0
  local resume=(); [[ -f $out/run.json ]] && resume=(--resume)
  "${U[@]}" drawing-predict --benchmark "$BENCH" --split dev --backend transformers \
    --model "Qwen/Qwen3.5-$size" --revision "${REV[$size]}" --long-side 2560 --output "$out" \
    "${resume[@]}" "$@" | grep -E "^done|^error"
  "${U[@]}" drawing-eval --benchmark "$BENCH" --split dev --predictions "$out/predictions" \
    --output "$out/metrics.json" --per-sheet "$out/per_sheet.jsonl" | tail -n 3
}

train 2B
select_score 2B qwen3.5-2b-r1 --adapter build/p1.2/r1-2B/adapter
train 0.8B
select_score 0.8B qwen3.5-0.8b-r1 --adapter build/p1.2/r1-0.8B/adapter
select_score 2B qwen3.5-2b-raw
select_score 0.8B qwen3.5-0.8b-raw
echo "== $(date -Is) all finished"
