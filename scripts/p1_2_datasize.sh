#!/usr/bin/env bash
# P1.2 data-size ablation on the 2B (spec docs/specs/p1-2-finetune.md "Size"; decision log
# 2026-11-27): run-1 recipe with N training drawings, scored on p1.2-select-v1 at 2560 px.
# Usage: scripts/p1_2_datasize.sh N   (N = 500 or 2000). Each step skips if done.
set -euo pipefail
cd "$(dirname "$0")/.."
N=$1
REV=15852e8c16360a2fea060d615a32b45270f8a8fc
DATA=build/train/p1.2-v1-n$N
RUN=build/p1.2/r1-2B-n$N
OUT=artifacts/p1.2/select/qwen3.5-2b-r1-n$N/2560
BENCH=build/benchmarks/p1.2-select
U=(uv run --extra gpu --extra train)

echo "== $(date -Is) data $DATA"
[[ -f $DATA/dataset.json ]] || uv run drawing-train-data --output "$DATA" \
  --lock benchmarks/frozen/p1.0-synthetic-v1.lock.json --drawings "$N" --val-drawings 100 | tail -n 2

echo "== $(date -Is) train $RUN"
[[ -f $RUN/train.json ]] || "${U[@]}" drawing-train --dataset "$DATA" --output "$RUN" \
  --model Qwen/Qwen3.5-2B --revision $REV --long-side 2560 --epochs 1 --grad-accum 8 \
  --eval-every 50 --val-limit 50 | grep -E "^val|^done|^error"
mkdir -p artifacts/p1.2/r1-2B-n$N && cp "$RUN"/train.json "$RUN"/steps.jsonl "$RUN"/val.jsonl \
  "$DATA"/dataset.json artifacts/p1.2/r1-2B-n$N/

echo "== $(date -Is) predict $OUT"
if [[ ! -f $OUT/metrics.json ]]; then
  resume=(); [[ -f $OUT/run.json ]] && resume=(--resume)
  "${U[@]}" drawing-predict --benchmark "$BENCH" --split dev --backend transformers \
    --model Qwen/Qwen3.5-2B --revision $REV --adapter "$RUN/adapter" --long-side 2560 \
    --output "$OUT" "${resume[@]}" | grep -E "^done|^error"
  "${U[@]}" drawing-eval --benchmark "$BENCH" --split dev --predictions "$OUT/predictions" \
    --output "$OUT/metrics.json" --per-sheet "$OUT/per_sheet.jsonl" | tail -n 3
fi
echo "== $(date -Is) all finished"
