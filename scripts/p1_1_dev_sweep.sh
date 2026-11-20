#!/usr/bin/env bash
# P1.1 dev sweep (spec docs/specs/p1-1-baseline.md): teacher once at full
# resolution, both students at five resolutions. dev split only. Resumable:
# rerunning continues unfinished runs and skips finished ones.
#
#   scripts/p1_1_dev_sweep.sh [benchmark-root]   (default build/benchmarks/p1.0-dev)
set -euo pipefail
cd "$(dirname "$0")/.."

LOCK=benchmarks/frozen/p1.0-synthetic-v1.lock.json
BENCH=${1:-build/benchmarks/p1.0-dev}
OUT=artifacts/p1.1/dev
TEACHER=qwen3.8:27b
declare -A REV=(
  [Qwen/Qwen3.5-9B]=c202236235762e1c871ad0ccb60c8ee5ba337b9a
  [Qwen/Qwen3.5-4B]=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
)
SIDES=(2048 1024 1536 2560 3307)  # 2048 first: most informative early

if [[ ! -f $BENCH/manifest.jsonl ]]; then
  uv run drawing-build-benchmark --lock "$LOCK" --split dev --output "$BENCH"
fi

finished() {  # run dir -> true when every planned sheet is logged
  local dir=$1
  [[ -f $dir/run.json && -f $dir/sheets.jsonl ]] || return 1
  local planned done
  planned=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['sheets_planned'])" "$dir/run.json")
  done=$(wc -l < "$dir/sheets.jsonl")
  [[ $done -ge $planned ]]
}

score() {  # run dir
  local dir=$1
  uv run --extra gpu drawing-eval --benchmark "$BENCH" --split dev \
    --predictions "$dir/predictions" --output "$dir/metrics.json" \
    --per-sheet "$dir/per_sheet.jsonl" | tail -n 3
}

predict() {  # run dir, then drawing-predict arguments
  local dir=$1
  shift
  if finished "$dir"; then
    echo "== done already: $dir"
  else
    local resume=()
    [[ -f $dir/run.json ]] && resume=(--resume)
    echo "== $(date -Is) start $dir"
    uv run --extra gpu drawing-predict --benchmark "$BENCH" --split dev --output "$dir" \
      "${resume[@]}" "$@"
  fi
  [[ -f $dir/metrics.json ]] || score "$dir"
}

# Teacher (ollama, Q4) at full resolution, then free the GPU for the students.
predict "$OUT/qwen3.8-27b-q4/3307" --backend ollama --model "$TEACHER" --long-side 3307
ollama stop "$TEACHER" || true

for side in "${SIDES[@]}"; do
  for model in Qwen/Qwen3.5-9B Qwen/Qwen3.5-4B; do
    name=$(basename "$model" | tr '[:upper:]' '[:lower:]')
    predict "$OUT/$name/$side" --backend transformers --model "$model" \
      --revision "${REV[$model]}" --long-side "$side"
  done
done
echo "== $(date -Is) sweep finished"
