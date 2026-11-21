#!/usr/bin/env bash
# P1.2 run 2: vision-LoRA ablation (spec docs/specs/p1-2-finetune.md, "Method").
# Same data and hyperparameters as run 1, plus LoRA on the vision tower; dev only.
set -euo pipefail
cd "$(dirname "$0")/.."
REV=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
BENCH=build/benchmarks/p1.0-dev
RUN=build/p1.2/r2-vision
U=(uv run --extra gpu --extra train)

echo "== $(date -Is) train $RUN"
[[ -f $RUN/train.json ]] || "${U[@]}" drawing-train --dataset build/train/p1.2-v1 --output "$RUN" \
  --model Qwen/Qwen3.5-4B --revision $REV --long-side 2560 --epochs 1 --grad-accum 8 \
  --eval-every 50 --val-limit 50 --vision-lora
mkdir -p artifacts/p1.2/r2-vision && cp "$RUN"/train.json "$RUN"/steps.jsonl "$RUN"/val.jsonl artifacts/p1.2/r2-vision/

OUT=artifacts/p1.2/dev/qwen3.5-4b-r2-vision/2560
echo "== $(date -Is) predict $OUT"
resume=(); [[ -f $OUT/run.json ]] && resume=(--resume)
"${U[@]}" drawing-predict --benchmark "$BENCH" --split dev --backend transformers \
  --model Qwen/Qwen3.5-4B --revision $REV --adapter "$RUN/adapter" --long-side 2560 \
  --output "$OUT" "${resume[@]}" | grep -E "^done|^error"
"${U[@]}" drawing-eval --benchmark "$BENCH" --split dev --predictions "$OUT/predictions" \
  --output "$OUT/metrics.json" --per-sheet "$OUT/per_sheet.jsonl" | tail -n 3
echo "== $(date -Is) all finished"
