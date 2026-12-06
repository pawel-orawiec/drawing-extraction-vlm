#!/usr/bin/env bash
# Spec P1.2r phase 3: score each 2B candidate (merged LoRA, the frozen student's dev
# command otherwise) on the 200 generated `dev` sheets (build/benchmarks/p1.0-dev) and
# the 20 real `dev` sheets (build/benchmarks/p1.0-human-dev). A scored run is skipped;
# an interrupted one resumes. Usage: scripts/p1_2r_candidates.sh cand-a|cand-b ...
set -euo pipefail
cd "$(dirname "$0")/.."
R2=15852e8c16360a2fea060d615a32b45270f8a8fc
log=build/p1_2r-candidates.log
export UV_NO_SYNC=1
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$log"; }
curl -s localhost:11434/api/generate -d '{"model":"qwen3.8:27b","keep_alive":0}' > /dev/null || true
for cand in "$@"; do
  adapter=build/p1.2r/$cand-2B/adapter
  [ -f "$adapter/adapter_model.safetensors" ] || { say "no adapter for $cand"; exit 1; }
  for set in gen real; do
    case $set in
      gen) bench=build/benchmarks/p1.0-dev ;;
      real) bench=build/benchmarks/p1.0-human-dev ;;
    esac
    dir=artifacts/p1.2r/dev-$set/$cand
    [ -f "$dir/metrics.json" ] && { say "skip $cand $set (scored)"; continue; }
    resume=(); [ -f "$dir/run.json" ] && resume=(--resume)
    say "start $cand $set"
    uv run --extra gpu --extra train drawing-predict --benchmark "$bench" --split dev \
      --backend transformers --model Qwen/Qwen3.5-2B --revision "$R2" --long-side 2560 \
      --adapter "$adapter" --merge-adapter --output "$dir" "${resume[@]}" >> "$log" 2>&1 \
      || { say "fail $cand $set"; exit 1; }
    uv run drawing-eval --benchmark "$bench" --split dev --predictions "$dir/predictions" \
      --output "$dir/metrics.json" --per-sheet "$dir/per_sheet.jsonl" > /dev/null
    say "done $cand $set"
  done
done
