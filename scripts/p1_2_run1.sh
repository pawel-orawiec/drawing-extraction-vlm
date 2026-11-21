#!/usr/bin/env bash
# P1.2 first training run and its dev evaluation (spec docs/specs/p1-2-finetune.md),
# plus the kernel-parity re-run of the raw student with fla-core. dev only.
set -euo pipefail
cd "$(dirname "$0")/.."
REV=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
BENCH=build/benchmarks/p1.0-dev
RUN=build/p1.2/r1
U=(uv run --extra gpu --extra train)

score() {
  "${U[@]}" drawing-eval --benchmark "$BENCH" --split dev --predictions "$1/predictions" \
    --output "$1/metrics.json" --per-sheet "$1/per_sheet.jsonl" | tail -n 3
}

echo "== $(date -Is) train $RUN"
[[ -f $RUN/train.json ]] || "${U[@]}" drawing-train --dataset build/train/p1.2-v1 --output "$RUN" \
  --model Qwen/Qwen3.5-4B --revision $REV --long-side 2560 --epochs 1 --grad-accum 8 \
  --eval-every 50 --val-limit 50
mkdir -p artifacts/p1.2/r1 && cp "$RUN"/train.json "$RUN"/steps.jsonl "$RUN"/val.jsonl artifacts/p1.2/r1/

OUT=artifacts/p1.2/dev/qwen3.5-4b-r1/2560
echo "== $(date -Is) predict $OUT"
resume=(); [[ -f $OUT/run.json ]] && resume=(--resume)
"${U[@]}" drawing-predict --benchmark "$BENCH" --split dev --backend transformers \
  --model Qwen/Qwen3.5-4B --revision $REV --adapter "$RUN/adapter" --long-side 2560 \
  --output "$OUT" "${resume[@]}" | grep -E "^done|^error"
score "$OUT"

RAW=artifacts/p1.2/dev/qwen3.5-4b-raw-fla/2560
echo "== $(date -Is) predict $RAW"
resume=(); [[ -f $RAW/run.json ]] && resume=(--resume)
"${U[@]}" drawing-predict --benchmark "$BENCH" --split dev --backend transformers \
  --model Qwen/Qwen3.5-4B --revision $REV --long-side 2560 \
  --output "$RAW" "${resume[@]}" | grep -E "^done|^error"
score "$RAW"
echo "== $(date -Is) all finished"
